import logging

from openai.types.chat import ChatCompletion

from halex.debug_trace import _describe_response, install_llm_request_logging


def _completion(content, finish_reason, reasoning=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen",
            "choices": [
                {"index": 0, "finish_reason": finish_reason, "message": message}
            ],
            "usage": {
                "prompt_tokens": 9000,
                "completion_tokens": 8192,
                "total_tokens": 17192,
                "completion_tokens_details": {"reasoning_tokens": 8100},
            },
        }
    )


def _parse(completion, **model_kwargs):
    from agno.models.openai.like import OpenAILike

    install_llm_request_logging()
    model = OpenAILike(id="qwen", api_key="x", **model_kwargs)
    return model._parse_provider_response(completion)


def test_finish_reason_and_usage_are_kept_and_described():
    response = _parse(_completion("", "length", reasoning="thinking..."))

    assert response.provider_data["finish_reason"] == "length"
    described = _describe_response(response)
    assert "finish_reason=length" in described
    assert "out=8192" in described and "reasoning=8100" in described
    assert "reasoning_chars=11" in described
    assert described.endswith("<empty>")


def test_token_limit_warns_without_debug(caplog):
    with caplog.at_level(logging.WARNING, logger="halex.llm"):
        _parse(_completion("", "length"), max_tokens=8192)

    assert "hit the token limit (max_tokens=8192)" in caplog.text


def test_normal_stop_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="halex.llm"):
        response = _parse(_completion('{"a": 1}', "stop"))

    assert response.provider_data["finish_reason"] == "stop"
    assert "token limit" not in caplog.text


def test_pipeline_steps_fail_fast_and_cast_retries_once(tmp_path, mock_model):
    from halex import HALEX
    from halex.models.step_identifier import STEP_IDENTIFIER

    halex = HALEX(model=mock_model, global_task="Testing.", expert_save_dir=str(tmp_path))

    steps = {step.name: step for step in halex.steps}
    assert all(step.on_error == "fail" for step in steps.values())
    assert steps[STEP_IDENTIFIER.CAST].max_retries == 1
