"""Checked structured-output calls.

When a model's reply cannot be parsed into an agent's ``output_schema`` (an
empty reply because reasoning used up ``max_tokens``, truncated JSON, ...),
agno does not raise: it logs "Failed to convert response to output_schema"
and hands back the raw string as ``RunOutput.content``. Code that trusts the
content then fails much later with errors like ``'str' object has no
attribute 'learning_output'``. ``run_structured`` checks the content right
away and retries the call instead.
"""

import logging
from typing import TypeVar

from agno.agent import Agent
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model gave no reply matching the expected schema, even after
    retrying."""


def _coerce(content: object, schema: type[SchemaT]) -> SchemaT | None:
    if isinstance(content, schema):
        return content
    try:
        if isinstance(content, dict):
            return schema.model_validate(content)
        if isinstance(content, str) and content.strip():
            return schema.model_validate_json(content)
    except ValidationError:
        pass
    return None


def _preview(content: object, limit: int = 200) -> str:
    text = repr(content)
    return text if len(text) <= limit else text[:limit] + "..."


def run_structured(
    agent: Agent,
    prompt: str,
    schema: type[SchemaT],
    attempts: int = 2,
    run=None,
) -> SchemaT:
    """Run ``agent`` on ``prompt`` and return its reply as ``schema``.

    A reply that is not ``schema`` (nor a dict / JSON string that validates
    against it) is retried, ``attempts`` calls in all. Raises
    ``StructuredOutputError`` if no call gave a valid reply.

    ``run`` is the callable that runs the agent (default ``agent.run``); pass
    ``super().run`` from an Agent subclass that overrides ``run``.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    run = run or agent.run
    name = getattr(agent, "name", None) or type(agent).__name__

    content: object = None
    for attempt in range(1, attempts + 1):
        content = run(prompt).content
        result = _coerce(content, schema)
        if result is not None:
            if attempt > 1:
                logger.info(
                    "%s: valid %s on attempt %d/%d",
                    name,
                    schema.__name__,
                    attempt,
                    attempts,
                )
            return result
        logger.warning(
            "%s: reply is not a valid %s (attempt %d/%d, got %s: %s) — %s. "
            "An empty reply usually means the model hit its token limit "
            "while reasoning; see finish_reason in the halex.llm log.",
            name,
            schema.__name__,
            attempt,
            attempts,
            type(content).__name__,
            _preview(content),
            "retrying" if attempt < attempts else "giving up",
        )

    raise StructuredOutputError(
        f"{name}: no valid {schema.__name__} after {attempts} attempt(s); "
        f"last reply ({type(content).__name__}): {_preview(content)}"
    )
