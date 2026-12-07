import pytest

from halex.decision.client import DecisionModelError, NoulQuestion
from tests.decision.fake_system_one import fake_decision_model


def test_nouls_sends_system_one_request_and_maps_answers():
    requests = []
    dm = fake_decision_model(
        lambda state, q: 0.9 if "first" in q["instructions"] else 0.2, requests
    )

    result = dm.nouls(
        state={"x": 1},
        questions={
            "a name with spaces": NoulQuestion("the first question", true="t", false="f"),
            "other": NoulQuestion("the second question"),
        },
        purpose="test",
    )

    assert result == {"a name with spaces": 0.9, "other": 0.2}
    request, body = requests[0]
    assert request.url.path == "/v1/systemone"
    assert request.headers["authorization"] == "Bearer test-key"
    assert body["model"] == "jev-latest"
    assert body["state"] == {"x": 1}
    questions = list(body["questions"].values())
    assert questions[0] == {
        "type": "noul",
        "instructions": "the first question",
        "criteria": {"true": "t", "false": "f"},
    }
    assert "criteria" not in questions[1]

    [call] = dm.call_log
    assert call.purpose == "test"
    assert call.model == "jev-1.14.0"
    assert call.input_tokens == 100
    assert call.num_questions == 2


def test_retries_on_rate_limit():
    dm = fake_decision_model(lambda s, q: 0.5, status_sequence=[429, 529, 200])
    assert dm.nouls("s", {"q": NoulQuestion("?")}) == {"q": 0.5}


def test_client_error_raises():
    dm = fake_decision_model(lambda s, q: 0.5, status_sequence=[422])
    with pytest.raises(DecisionModelError, match="422"):
        dm.nouls("s", {"q": NoulQuestion("?")})


def test_empty_questions_rejected():
    dm = fake_decision_model(lambda s, q: 0.5)
    with pytest.raises(ValueError):
        dm.system_one("s", {})
