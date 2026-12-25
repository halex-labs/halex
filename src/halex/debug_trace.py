"""Debug tracing for hunting hangs and deadlocks.

All of it is silent unless the ``halex`` logger is enabled for DEBUG (see
``enable_verbose_logging``); the disabled path costs one level check.

- ``trace_methods`` / ``traced``: log entry, exit (with duration) and
  exceptions of every method of a class / of one function. Every record
  carries the thread name, so an "enter" without a matching "exit" shows
  which thread is stuck where.
- ``install_llm_request_logging``: log every request sent to an LLM (all
  messages, tools, response format) and its response, at the agno ``Model``
  layer. This also covers models that FastICRL drives internally.
"""

import functools
import inspect
import itertools
import logging
import reprlib
import threading
import time
from typing import Any

PACKAGE_LOGGER_NAME = "halex"

_trace_logger = logging.getLogger(f"{PACKAGE_LOGGER_NAME}.trace")
_llm_logger = logging.getLogger(f"{PACKAGE_LOGGER_NAME}.llm")

_repr = reprlib.Repr()
_repr.maxstring = 160
_repr.maxother = 160
_repr.maxlist = 8
_repr.maxdict = 8
_repr.maxlevel = 3

_call_ids = itertools.count(1)
_TRACED_MARKER = "__halex_traced__"


def _short(value: Any) -> str:
    try:
        return _repr.repr(value)
    except Exception:  # a broken __repr__ must never break the traced call
        return f"<{type(value).__name__}>"


def _format_args(args: tuple, kwargs: dict, skip_first: bool) -> str:
    parts = [_short(a) for a in (args[1:] if skip_first else args)]
    parts += [f"{k}={_short(v)}" for k, v in kwargs.items()]
    return ", ".join(parts)


def traced(func=None, *, name: str | None = None, is_method: bool | None = None):
    """Log entry/exit/exception of ``func`` at DEBUG on ``halex.trace``."""
    if func is None:
        return functools.partial(traced, name=name, is_method=is_method)
    if getattr(func, _TRACED_MARKER, False):
        return func

    qualname = name or func.__qualname__
    if is_method is None:
        params = list(inspect.signature(func).parameters)
        is_method = bool(params) and params[0] in ("self", "cls")

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            if not _trace_logger.isEnabledFor(logging.DEBUG):
                return await func(*args, **kwargs)
            call_id = next(_call_ids)
            _trace_logger.debug(
                "→ #%d %s(%s)", call_id, qualname, _format_args(args, kwargs, is_method)
            )
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
            except BaseException as exc:
                _trace_logger.debug(
                    "✗ #%d %s raised %s: %s after %.2fs",
                    call_id, qualname, type(exc).__name__, exc, time.perf_counter() - start,
                )
                raise
            _trace_logger.debug(
                "← #%d %s (%.2fs) -> %s",
                call_id, qualname, time.perf_counter() - start, _short(result),
            )
            return result

        setattr(async_wrapper, _TRACED_MARKER, True)
        return async_wrapper

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not _trace_logger.isEnabledFor(logging.DEBUG):
            return func(*args, **kwargs)
        call_id = next(_call_ids)
        _trace_logger.debug(
            "→ #%d %s(%s)", call_id, qualname, _format_args(args, kwargs, is_method)
        )
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            _trace_logger.debug(
                "✗ #%d %s raised %s: %s after %.2fs",
                call_id, qualname, type(exc).__name__, exc, time.perf_counter() - start,
            )
            raise
        _trace_logger.debug(
            "← #%d %s (%.2fs) -> %s",
            call_id, qualname, time.perf_counter() - start, _short(result),
        )
        return result

    setattr(wrapper, _TRACED_MARKER, True)
    return wrapper


# Pydantic hooks and similar framework callbacks are left alone.
_SKIP_PREFIXES = ("__", "model_")


def trace_methods(cls):
    """Class decorator: trace every method defined directly on ``cls``
    (plain, static and class methods; dunders and pydantic hooks excluded)."""
    for attr, value in list(vars(cls).items()):
        if attr.startswith(_SKIP_PREFIXES):
            continue
        qualname = f"{cls.__name__}.{attr.removeprefix(f'_{cls.__name__}')}"
        if isinstance(value, staticmethod):
            wrapped = staticmethod(traced(value.__func__, name=qualname, is_method=False))
        elif isinstance(value, classmethod):
            wrapped = classmethod(traced(value.__func__, name=qualname, is_method=True))
        elif inspect.isfunction(value):
            wrapped = traced(value, name=qualname, is_method=True)
        else:
            continue
        setattr(cls, attr, wrapped)
    return cls


# --------------------------------------------------------------------------
# LLM request / response logging
# --------------------------------------------------------------------------

_install_lock = threading.Lock()
_installed = False


def _message_text(message: Any) -> str:
    role = getattr(message, "role", "?")
    lines = [f"[{role}]"]
    content = getattr(message, "content", None)
    if content is not None:
        lines.append(content if isinstance(content, str) else _short(content))
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        lines.append(f"tool_calls: {tool_calls}")
    tool_name = getattr(message, "tool_name", None)
    if tool_name:
        lines[0] = f"[{role}: {tool_name}]"
    return "\n".join(lines)


def _describe_request(model: Any, kwargs: dict) -> str:
    parts = []
    response_format = kwargs.get("response_format")
    if response_format is not None:
        parts.append(
            "response_format="
            + getattr(response_format, "__name__", type(response_format).__name__)
        )
    tools = kwargs.get("tools")
    if tools:
        names = [
            (t.get("function", {}).get("name") or t.get("name", "?"))
            if isinstance(t, dict)
            else getattr(t, "name", "?")
            for t in tools
        ]
        parts.append(f"tools={names}")
    messages = kwargs.get("messages") or []
    header = f"model={getattr(model, 'id', '?')} {' '.join(parts)}".rstrip()
    body = "\n---\n".join(_message_text(m) for m in messages)
    return f"{header} | {len(messages)} message(s)\n{body}"


def _describe_completion(response: Any) -> str:
    """One line with finish_reason, token usage and reasoning length — the
    facts needed to tell an empty answer caused by max_tokens (finish_reason
    "length", reasoning eating the budget) from a server-side failure."""
    provider_data = getattr(response, "provider_data", None) or {}
    usage = getattr(response, "response_usage", None)
    reasoning = getattr(response, "reasoning_content", None)
    parts = [f"finish_reason={provider_data.get('finish_reason', '?')}"]
    if usage is not None:
        parts.append(
            f"tokens in={getattr(usage, 'input_tokens', '?')} "
            f"out={getattr(usage, 'output_tokens', '?')} "
            f"reasoning={getattr(usage, 'reasoning_tokens', '?')}"
        )
    if reasoning:
        parts.append(f"reasoning_chars={len(reasoning)}")
    return "[" + ", ".join(parts) + "]"


def _describe_response(response: Any) -> str:
    content = getattr(response, "content", None)
    parsed = getattr(response, "parsed", None)
    tool_calls = getattr(response, "tool_calls", None)
    parts = []
    if content is not None:
        parts.append(content if isinstance(content, str) else _short(content))
    if parsed is not None and content is None:
        parts.append(f"parsed: {_short(parsed)}")
    if tool_calls:
        parts.append(f"tool_calls: {tool_calls}")
    body = "\n".join(parts) or "<empty>"
    return f"{_describe_completion(response)}\n{body}"


def _install_finish_reason_capture() -> None:
    """agno's OpenAI-compatible models drop the response's finish_reason.
    Keep it in ``provider_data["finish_reason"]``, and warn — whatever the
    log level — when a reply was cut off by the token limit, since agno then
    silently turns the truncated structured output into a raw string."""
    try:
        from agno.models.openai.chat import OpenAIChat
    except ImportError:  # openai extra not installed
        return

    original_parse = OpenAIChat._parse_provider_response

    @functools.wraps(original_parse)
    def parse_provider_response(self, response, *args, **kwargs):
        model_response = original_parse(self, response, *args, **kwargs)
        choices = getattr(response, "choices", None) or []
        finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
        if finish_reason is not None:
            if model_response.provider_data is None:
                model_response.provider_data = {}
            model_response.provider_data["finish_reason"] = finish_reason
        if finish_reason == "length":
            _llm_logger.warning(
                "LLM reply from %s hit the token limit (max_tokens=%s) %s — "
                "content is likely truncated or empty",
                getattr(self, "id", "?"),
                getattr(self, "max_tokens", None)
                or getattr(self, "max_completion_tokens", None),
                _describe_completion(model_response),
            )
        return model_response

    OpenAIChat._parse_provider_response = parse_provider_response


def install_llm_request_logging() -> None:
    """Patch agno's ``Model`` so every LLM call is logged on ``halex.llm``
    (request at DEBUG before it is sent, response — with finish_reason and
    token usage — or error after). Replies cut off by the token limit are
    logged at WARNING even without DEBUG. Safe to call repeatedly."""
    global _installed
    with _install_lock:
        if _installed:
            return
        from agno.models.base import Model

        original_sync = Model._invoke_with_retry
        original_async = Model._ainvoke_with_retry
        original_stream = Model._invoke_stream_with_retry
        original_astream = Model._ainvoke_stream_with_retry

        def _start(model, kwargs, kind):
            req_id = next(_call_ids)
            _llm_logger.debug(
                "LLM %s #%d → %s", kind, req_id, _describe_request(model, kwargs)
            )
            return req_id, time.perf_counter()

        def _fail(req_id, start, exc):
            _llm_logger.debug(
                "LLM #%d ✗ %s: %s after %.2fs",
                req_id, type(exc).__name__, exc, time.perf_counter() - start,
            )

        @functools.wraps(original_sync)
        def invoke_with_retry(self, **kwargs):
            if not _llm_logger.isEnabledFor(logging.DEBUG):
                return original_sync(self, **kwargs)
            req_id, start = _start(self, kwargs, "request")
            try:
                response = original_sync(self, **kwargs)
            except BaseException as exc:
                _fail(req_id, start, exc)
                raise
            _llm_logger.debug(
                "LLM #%d ← (%.2fs)\n%s",
                req_id, time.perf_counter() - start, _describe_response(response),
            )
            return response

        @functools.wraps(original_async)
        async def ainvoke_with_retry(self, **kwargs):
            if not _llm_logger.isEnabledFor(logging.DEBUG):
                return await original_async(self, **kwargs)
            req_id, start = _start(self, kwargs, "request (async)")
            try:
                response = await original_async(self, **kwargs)
            except BaseException as exc:
                _fail(req_id, start, exc)
                raise
            _llm_logger.debug(
                "LLM #%d ← (%.2fs)\n%s",
                req_id, time.perf_counter() - start, _describe_response(response),
            )
            return response

        @functools.wraps(original_stream)
        def invoke_stream_with_retry(self, **kwargs):
            if not _llm_logger.isEnabledFor(logging.DEBUG):
                yield from original_stream(self, **kwargs)
                return
            req_id, start = _start(self, kwargs, "stream request")
            chunks: list[str] = []
            try:
                for chunk in original_stream(self, **kwargs):
                    if isinstance(getattr(chunk, "content", None), str):
                        chunks.append(chunk.content)
                    yield chunk
            except BaseException as exc:
                _fail(req_id, start, exc)
                raise
            _llm_logger.debug(
                "LLM #%d ← stream done (%.2fs)\n%s",
                req_id, time.perf_counter() - start, "".join(chunks) or "<empty>",
            )

        @functools.wraps(original_astream)
        async def ainvoke_stream_with_retry(self, **kwargs):
            if not _llm_logger.isEnabledFor(logging.DEBUG):
                async for chunk in original_astream(self, **kwargs):
                    yield chunk
                return
            req_id, start = _start(self, kwargs, "stream request (async)")
            chunks: list[str] = []
            try:
                async for chunk in original_astream(self, **kwargs):
                    if isinstance(getattr(chunk, "content", None), str):
                        chunks.append(chunk.content)
                    yield chunk
            except BaseException as exc:
                _fail(req_id, start, exc)
                raise
            _llm_logger.debug(
                "LLM #%d ← stream done (%.2fs)\n%s",
                req_id, time.perf_counter() - start, "".join(chunks) or "<empty>",
            )

        Model._invoke_with_retry = invoke_with_retry
        Model._ainvoke_with_retry = ainvoke_with_retry
        Model._invoke_stream_with_retry = invoke_stream_with_retry
        Model._ainvoke_stream_with_retry = ainvoke_stream_with_retry
        _install_finish_reason_capture()
        _installed = True
