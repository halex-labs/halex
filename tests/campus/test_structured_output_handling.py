"""HALEX side of FastICRL's handling of unparseable LLM replies (an empty
reply after reasoning used up max_tokens makes agno return a raw string):
FastICRL retries and skips the attempt; HALEX must pass the retry setting on,
raise FastICRL's error from its own reward agent, and not die on the final
strategy update."""

from types import SimpleNamespace
from unittest.mock import patch

import fasticrl.icrl_learner as icrl
import pytest
from agno.agent import Agent
from fasticrl.learner.core import LearnerAgent
from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.reward.core import RewardAgent
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.strategist.core import StrategistAgent
from fasticrl.structured_output import StructuredOutputError

from halex.campus.core import Campus
from halex.campus.models.training_task_list import TrainingTask, TrainingTaskList
from halex.decision.reward import CriteriaRewardAgent

GOOD = LearnerOutput(decision="EXPLORE", reflection="r", learning_output="A poem.")


def _replies(*contents):
    queue = list(contents)
    return lambda prompt: SimpleNamespace(content=queue.pop(0))


def _campus(mock_model, tmp_path, **kwargs) -> Campus:
    return Campus(
        global_task="Write poems.",
        expert_save_dir=str(tmp_path),
        learner_model=mock_model,
        reward_model=mock_model,
        strategy_model=mock_model,
        task_generator_model=mock_model,
        **kwargs,
    )


def test_criteria_reward_agent_raises_fasticrl_error(mock_model):
    agent = CriteriaRewardAgent(mock_model, {}, structured_output_retries=1)
    agent.run = _replies("", "")

    # FastICRL only skips the attempt for its own StructuredOutputError.
    with pytest.raises(StructuredOutputError):
        agent.generate_reward_output("T", "out")


def test_criteria_reward_agent_retries(mock_model):
    agent = CriteriaRewardAgent(mock_model, {}, structured_output_retries=1)
    agent.run = _replies("", RewardOutput(reward=1))

    assert agent.generate_reward_output("T", "out").reward == 1


def test_training_survives_bad_replies(mock_model, tmp_path):
    """One empty learner reply and a failed final strategy update: the expert
    is still trained and saved from the remaining attempts."""
    campus = _campus(mock_model, tmp_path, structured_output_retries=0)
    task_list = TrainingTaskList(
        tasks=[
            TrainingTask(task=f"Write poem {i}.", relevance_justification="r")
            for i in range(3)
        ]
    )

    # FastICRL calls super().run, so fake the replies on the Agent class.
    replies = {
        LearnerAgent: _replies(GOOD, "", GOOD),
        RewardAgent: _replies(RewardOutput(reward=1), RewardOutput(reward=1)),
        StrategistAgent: _replies(""),
    }

    def fake_run(self, prompt, *args, **kwargs):
        return replies[type(self)](prompt)

    real_init = icrl.ICRLLearner.__init__
    learners = []

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        assert kwargs["structured_output_retries"] == 0
        learners.append(self)

    with (
        patch("halex.campus.core.Agent") as MockAgent,
        patch.object(Agent, "run", fake_run),
        patch.object(icrl.ICRLLearner, "__init__", init),
    ):
        MockAgent.return_value.run.return_value.content = task_list
        name = campus.train_new_expert(
            expert_name="Seasonal Poem Writer",
            expert_task="Write seasonal poems.",
            description="d",
            closest_existing_expert="none",
        )

    assert name == "seasonal_poem_writer"
    assert (tmp_path / "seasonal_poem_writer.yaml").is_file()
    (learner,) = learners
    assert [a.task for a in learner.buffer] == ["Write poem 0.", "Write poem 2."]
    assert learner.skipped_attempts == 1
    assert learner.strategy == ""
