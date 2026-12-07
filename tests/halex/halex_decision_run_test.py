"""End-to-end HALEX runs with a decision model (Jev) as Caster and/or Reward
agent. These call the real LLM and the real System One API, so they cost
money and need OPENAI_TEST_API_KEY and TYPESAFE_API_KEY in .env.

Run with:  .venv/bin/python -m pytest tests/halex/halex_decision_run_test.py --run-api
"""

import logging
import os

import pytest
from agno.run.workflow import WorkflowRunOutput
from dotenv import load_dotenv

from halex import HALEX
from halex.decision import DecisionModel

LOGGER = logging.getLogger(__name__)

GLOBAL_TASK = "Poem writing."
PROMPT = (
    "Write two short poems for my book: one about the deep ocean, "
    "one about rush-hour traffic in a big city."
)


@pytest.fixture
def decision_model() -> DecisionModel:
    load_dotenv()
    if not os.getenv("TYPESAFE_API_KEY"):
        pytest.skip("TYPESAFE_API_KEY not set")
    return DecisionModel(model=os.getenv("TYPESAFE_DEFAULT_MODEL", "jev-latest"))


def _log_run(pipeline: HALEX, out: WorkflowRunOutput) -> None:
    LOGGER.info("Answer:\n%s", out.content)
    LOGGER.info("Used experts: %s", out.metadata.get("experts_by_task"))
    for d in out.metadata.get("routing_decisions", []):
        LOGGER.info(
            "Routing [%s] assigned=%s trained_new=%s probs=%s",
            d["task_id"],
            d["assigned"],
            d["trained_new"],
            {k: round(v, 3) for k, v in d["probabilities"].items()},
        )
    rewards = [r.reward for r in pipeline.campus.reward_records]
    if rewards:
        LOGGER.info("Decision rewards: %s", rewards)
    if pipeline.decision_model is not None:
        calls = pipeline.decision_model.call_log
        LOGGER.info(
            "Decision calls: %d, total %.2fs, %d input tokens",
            len(calls),
            sum(c.latency_s for c in calls),
            sum(c.input_tokens or 0 for c in calls),
        )


@pytest.mark.api
@pytest.mark.parametrize(
    ("caster", "reward"),
    [
        ("llm", "llm"),  # baseline
        ("decision", "llm"),  # decision model as Caster only
        ("llm", "decision"),  # decision model as Reward agent only
        ("decision", "decision"),  # both
    ],
)
def test_cold_start_run(g_data, decision_model, tmp_path, caster, reward):
    """Empty expert pool: every configuration has to train experts, so both
    the Caster and the Reward agent are exercised."""
    pipeline = HALEX(
        model=g_data["model"],
        global_task=GLOBAL_TASK,
        expert_save_dir=str(tmp_path),
        caster=caster,
        reward=reward,
        decision_model=decision_model,
    )

    out = pipeline.run(PROMPT)
    _log_run(pipeline, out)

    assert out.content
    assert out.metadata["used_experts"]
    for expert_id in out.metadata["used_experts"]:
        assert (tmp_path / f"{expert_id}.yaml").is_file()

    if caster == "decision":
        decisions = out.metadata["routing_decisions"]
        assert decisions and all(d["assigned"] for d in decisions)
    if reward == "decision":
        assert pipeline.campus.reward_records


@pytest.mark.api
def test_decision_caster_reuses_pool_on_warm_start(g_data, decision_model, tmp_path):
    """Second identical request on the same pool should reuse the experts
    trained by the first one instead of training new ones."""

    def make() -> HALEX:
        return HALEX(
            model=g_data["model"],
            global_task=GLOBAL_TASK,
            expert_save_dir=str(tmp_path),
            caster="decision",
            reward="decision",
            decision_model=decision_model,
        )

    first = make()
    _log_run(first, first.run(PROMPT))
    pool_after_first = sorted(p.name for p in tmp_path.glob("*.yaml"))
    assert pool_after_first, "first run trained no experts — check the logs"

    second = make()
    out = second.run(PROMPT)
    _log_run(second, out)

    assert sorted(p.name for p in tmp_path.glob("*.yaml")) == pool_after_first
    assert out.metadata["routing_decisions"]
    assert all(d["trained_new"] is None for d in out.metadata["routing_decisions"])
