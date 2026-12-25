"""Thin client for decision models that speak the TypeSafe System One API.

Works against Jev (https://api.typesafe.ai) and against a local Kev server
(``python -m kev.serve``), which exposes the same ``POST /v1/systemone``
endpoint. Plain ``httpx`` is used instead of the TypeSafe SDK so that both
backends need nothing beyond what HALEX already depends on.

Every call is recorded in ``call_log`` (purpose, latency, input tokens,
answering model version) so that per-decision latency and cost can be
evaluated (RQ3) without extra instrumentation.
"""

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from halex.debug_trace import trace_methods

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.typesafe.ai"
DEFAULT_MODEL = "jev-latest"
_RETRY_STATUS = {429, 529}


class DecisionModelError(RuntimeError):
    """Raised when the decision model API returns an error or bad payload."""


@dataclass
class DecisionCall:
    purpose: str
    latency_s: float
    input_tokens: int | None
    model: str | None
    num_questions: int


@dataclass
class NoulQuestion:
    """A yes/no question. Its answer is the probability of "yes"."""

    instructions: str
    true: str | None = None
    false: str | None = None

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {"type": "noul", "instructions": self.instructions}
        if self.true is not None or self.false is not None:
            body["criteria"] = {"true": self.true, "false": self.false}
        return body


@trace_methods
@dataclass
class DecisionModel:
    """Client for a System One compatible decision model (Jev or Kev).

    Args:
        model: Model name or alias, e.g. ``jev-latest``, ``jev-1.14.0`` or
            ``kev-latest``. Pin a version when tuning thresholds.
        api_key: Bearer token. Defaults to ``TYPESAFE_API_KEY``. Optional for
            a local Kev server without ``KEV_API_KEY``.
        base_url: Defaults to ``TYPESAFE_BASE_URL`` or the TypeSafe API. Use
            e.g. ``http://127.0.0.1:8009`` for a local Kev server.
    """

    model: str = field(
        default_factory=lambda: os.environ.get("TYPESAFE_DEFAULT_MODEL", DEFAULT_MODEL)
    )
    api_key: str | None = field(
        default_factory=lambda: os.environ.get("TYPESAFE_API_KEY"), repr=False
    )
    base_url: str = field(
        default_factory=lambda: os.environ.get("TYPESAFE_BASE_URL", DEFAULT_BASE_URL)
    )
    timeout_s: float = 60.0
    max_retries: int = 3
    transport: httpx.BaseTransport | None = field(default=None, repr=False)

    call_log: list[DecisionCall] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._client = httpx.Client(
            base_url=self.base_url.rstrip("/"),
            headers=headers,
            timeout=self.timeout_s,
            transport=self.transport,
        )
        self._lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    # Clients are shared across threads (parallel ICRL batches) and copied by
    # agno/pydantic in places; a deepcopy must not duplicate the connection.
    def __deepcopy__(self, memo):
        return self

    def system_one(
        self, state: Any, questions: dict[str, dict[str, Any]], purpose: str = ""
    ) -> dict[str, Any]:
        """Send one raw System One request and return the parsed response."""
        if not questions:
            raise ValueError("questions must not be empty")

        body = {"model": self.model, "state": state, "questions": questions}
        logger.debug(
            "Decision request [%s] → %s/v1/systemone\n%s",
            purpose or "-",
            self.base_url,
            json.dumps(body, indent=2, ensure_ascii=False, default=str),
        )

        start = time.perf_counter()
        response = self._post_with_retry(body)
        latency = time.perf_counter() - start

        try:
            data = response.json()
            answers = data["answers"]
        except (ValueError, KeyError) as exc:
            raise DecisionModelError(
                f"Malformed System One response: {response.text[:500]}"
            ) from exc

        logger.debug(
            "Decision response [%s] ← (%.3fs)\n%s",
            purpose or "-",
            latency,
            json.dumps(answers, indent=2, ensure_ascii=False, default=str),
        )

        usage = data.get("usage") or {}
        call = DecisionCall(
            purpose=purpose,
            latency_s=latency,
            input_tokens=usage.get("input_tokens"),
            model=data.get("model"),
            num_questions=len(questions),
        )
        with self._lock:
            self.call_log.append(call)
        logger.debug(
            "Decision call [%s] %d question(s) in %.3fs (%s, %s input tokens)",
            purpose or "-",
            call.num_questions,
            latency,
            call.model,
            call.input_tokens,
        )
        return answers

    def nouls(
        self, state: Any, questions: dict[str, NoulQuestion], purpose: str = ""
    ) -> dict[str, float]:
        """Ask several independent yes/no questions about one state in a
        single call. Returns P(yes) per question name."""
        # Question names are user-chosen keys; arbitrary expert names or
        # criteria are mapped to safe keys and back.
        keys = {f"q{i}": name for i, name in enumerate(questions)}
        answers = self.system_one(
            state,
            {k: questions[name].to_json() for k, name in keys.items()},
            purpose=purpose,
        )

        result: dict[str, float] = {}
        for key, name in keys.items():
            try:
                result[name] = float(answers[key]["noul"])
            except (KeyError, TypeError, ValueError) as exc:
                raise DecisionModelError(
                    f"Missing noul answer for question '{name}'"
                ) from exc
        return result

    def _post_with_retry(self, body: dict[str, Any]) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post("/v1/systemone", json=body)
            except httpx.TransportError as exc:
                logger.debug(
                    "Decision request attempt %d/%d failed: %r",
                    attempt + 1, self.max_retries + 1, exc,
                )
                if attempt == self.max_retries:
                    raise DecisionModelError(f"Decision model unreachable: {exc}") from exc
                time.sleep(min(2**attempt * 0.5, 8.0))
                continue

            logger.debug(
                "Decision request attempt %d/%d -> HTTP %d",
                attempt + 1, self.max_retries + 1, response.status_code,
            )
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                retry_after = response.headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else 2**attempt * 0.5
                except ValueError:
                    delay = 2**attempt * 0.5
                time.sleep(min(delay, 30.0))
                continue

            if response.status_code >= 400:
                raise DecisionModelError(
                    f"System One request failed ({response.status_code}): "
                    f"{response.text[:500]}"
                )
            return response

        raise DecisionModelError("System One request failed after retries")
