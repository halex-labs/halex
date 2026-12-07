import json
from collections.abc import Callable

import httpx

from halex.decision.client import DecisionModel


def fake_decision_model(
    p_yes: Callable[[dict, dict], float],
    requests: list | None = None,
    status_sequence: list[int] | None = None,
) -> DecisionModel:
    """DecisionModel backed by an in-process fake of POST /v1/systemone.
    p_yes(state, question) returns P(yes) for each noul question."""
    statuses = list(status_sequence or [])

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if requests is not None:
            requests.append((request, body))
        if statuses:
            status = statuses.pop(0)
            if status != 200:
                return httpx.Response(status, headers={"retry-after": "0"}, text="err")
        answers = {
            key: {"type": "noul", "noul": p_yes(body["state"], q)}
            for key, q in body["questions"].items()
        }
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
        )

    return DecisionModel(
        model="jev-latest",
        api_key="test-key",
        base_url="https://decision.test",
        transport=httpx.MockTransport(handler),
    )
