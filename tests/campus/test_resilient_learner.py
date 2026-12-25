"""An unparseable LLM reply (agno hands back a raw string, e.g. an empty reply
after reasoning used up max_tokens) must not abort a whole expert training:
the call is retried, then only that attempt is skipped."""

from types import SimpleNamespace

import pytest
from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.strategist.models.strategy_output import StrategyOutput

from halex.campus.resilient_learner import ResilientICRLLearner
from halex.structured_output import StructuredOutputError, run_structured

GOOD = LearnerOutput(decision="EXPLORE", reflection="r", learning_output="A poem.")


def _replies(*contents):
    """Fake ``agent.run`` returning the given contents in turn."""
    calls = []
    queue = list(contents)

    def run(prompt):
        calls.append(prompt)
        return SimpleNamespace(content=queue.pop(0))

    run.calls = calls
    return run


def _learner(mock_model, tasks, attempts=2):
    return ResilientICRLLearner(
        learner_model=mock_model,
        reward_model=mock_model,
        strategy_model=mock_model,
        task_description="Write poems.",
        tasks=tasks,
        attempts=attempts,
    )


def _reward_ok(learner):
    learner.reward_agent.run = lambda prompt: SimpleNamespace(
        content=RewardOutput(reward=1)
    )


class TestRunStructured:
    def test_valid_reply_returned(self, mock_model):
        agent = SimpleNamespace(run=_replies(GOOD))
        assert run_structured(agent, "p", LearnerOutput) is GOOD

    def test_empty_reply_is_retried(self, mock_model):
        agent = SimpleNamespace(run=_replies("", GOOD))
        assert run_structured(agent, "p", LearnerOutput, attempts=2) is GOOD
        assert len(agent.run.calls) == 2

    def test_json_string_and_dict_are_accepted(self):
        as_json = GOOD.model_dump_json()
        assert run_structured(SimpleNamespace(run=_replies(as_json)), "p", LearnerOutput) == GOOD
        as_dict = GOOD.model_dump()
        assert run_structured(SimpleNamespace(run=_replies(as_dict)), "p", LearnerOutput) == GOOD

    def test_gives_up_after_attempts(self):
        agent = SimpleNamespace(run=_replies("", "garbage"))
        with pytest.raises(StructuredOutputError, match="LearnerOutput after 2"):
            run_structured(agent, "p", LearnerOutput, attempts=2)


class TestResilientICRLLearner:
    def test_agents_are_checked(self, mock_model):
        learner = _learner(mock_model, ["t1"])
        learner.learner_agent.run = _replies("", GOOD)
        _reward_ok(learner)

        learner.auto_learn()

        assert len(learner.learner_agent.run.calls) == 2
        assert [a.output for a in learner.buffer] == ["A poem."]

    def test_failed_attempt_is_skipped_not_fatal(self, mock_model):
        learner = _learner(mock_model, ["t1", "t2", "t3"], attempts=1)
        learner.learner_agent.run = _replies(GOOD, "", GOOD)
        _reward_ok(learner)

        learner.auto_learn()

        assert [a.task for a in learner.buffer] == ["t1", "t3"]
        assert learner.skipped_attempts == 1
        # The skipped attempt must not break the saved state either.
        assert len(learner.agent_save_state.buffer) == 2

    def test_failed_reward_skips_attempt(self, mock_model):
        learner = _learner(mock_model, ["t1", "t2"], attempts=1)
        learner.learner_agent.run = _replies(GOOD, GOOD)
        learner.reward_agent.run = _replies(RewardOutput(reward=1), "")

        learner.auto_learn()

        assert [a.task for a in learner.buffer] == ["t1"]

    def test_parallel_batch_skips_failed_attempt(self, mock_model):
        learner = _learner(mock_model, ["t1", "t2"], attempts=1)

        def run(prompt):
            return SimpleNamespace(content="" if "t2" in prompt else GOOD)

        learner.learner_agent.run = run
        _reward_ok(learner)

        learner.auto_learn(batch_size=2)

        assert [a.task for a in learner.buffer] == ["t1"]

    def test_all_attempts_failing_raises(self, mock_model):
        learner = _learner(mock_model, ["t1", "t2"], attempts=1)
        learner.learner_agent.run = _replies("", "")
        _reward_ok(learner)

        with pytest.raises(StructuredOutputError, match="All 2 training attempt"):
            learner.auto_learn()

    def test_failed_strategy_update_keeps_old_strategy(self, mock_model):
        learner = _learner(mock_model, ["t1"], attempts=1)
        learner.strategy = "old"
        learner.strategist_agent.run = _replies("")

        learner.update_strategy()

        assert learner.strategy == "old"

    def test_strategy_update_still_works(self, mock_model):
        learner = _learner(mock_model, ["t1"], attempts=1)
        learner.strategist_agent.run = _replies(StrategyOutput(strategy="new"))

        learner.update_strategy()

        assert learner.strategy == "new"
