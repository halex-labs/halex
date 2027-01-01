from unittest.mock import MagicMock, patch

import pytest
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.structured_output import StructuredOutputError

from halex.campus.models.training_task_list import TrainingTask, TrainingTaskList
from halex.decision.reward import (
    DEFAULT_CRITERIA,
    CriteriaRewardAgent,
    DecisionRewardAgent,
)
from tests.decision.fake_system_one import fake_decision_model


def test_decision_reward_is_scaled_mean_of_criteria_and_overall():
    requests = []
    # two criteria met with 1.0 / 0.4, overall question 0.7 -> mean 0.7 -> 7
    def p_yes(state, q):
        if "rhymes" in q["instructions"]:
            return 1.0
        if "four lines" in q["instructions"]:
            return 0.4
        return 0.7

    agent = DecisionRewardAgent(
        fake_decision_model(p_yes, requests),
        {"Write a poem.": ["It rhymes.", "It has four lines."]},
    )

    out = agent.generate_reward_output("Write a poem.", "Roses are red")

    assert out.reward == 7
    _, body = requests[0]
    assert body["state"] == {"task": "Write a poem.", "output": "Roses are red"}
    assert len(body["questions"]) == 3
    [record] = agent.reward_log
    assert abs(record.raw_reward - 7.0) < 1e-9


def test_decision_reward_falls_back_to_default_criteria():
    requests = []
    agent = DecisionRewardAgent(fake_decision_model(lambda s, q: 0.0, requests))
    assert agent.generate_reward_output("unknown task", "x").reward == 0
    assert len(requests[0][1]["questions"]) == len(DEFAULT_CRITERIA) + 1


def test_criteria_reward_agent_puts_criteria_into_prompt(mock_model):
    agent = CriteriaRewardAgent(mock_model, {"T": ["Must mention cats."]})
    reward = RewardOutput(reward=7)
    with patch.object(agent, "run", return_value=MagicMock(content=reward)) as run:
        assert agent.generate_reward_output("T", "out") == reward
    prompt = run.call_args.args[0]
    assert "<output>" in prompt and "out" in prompt
    assert "- Must mention cats." in prompt


def test_criteria_reward_agent_raises_on_unparseable_reply(mock_model):
    """A non-RewardOutput reply is retried, then raises StructuredOutputError,
    which FastICRL's training loop treats as one skipped attempt."""
    agent = CriteriaRewardAgent(mock_model, {"T": ["c"]})
    with patch.object(agent, "run", return_value=MagicMock(content="not json")) as run:
        with pytest.raises(StructuredOutputError):
            agent.generate_reward_output("T", "out")
    assert run.call_count == agent.structured_output_retries + 1


def test_training_task_list_exposes_criteria():
    tl = TrainingTaskList(
        tasks=[
            TrainingTask(task="A", relevance_justification="r", evaluation_criteria=["c1"]),
            TrainingTask(task="B", relevance_justification="r"),
        ]
    )
    assert tl.criteria_by_task == {"A": ["c1"], "B": []}
