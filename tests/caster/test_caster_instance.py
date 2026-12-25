from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from agno.agent import Agent

from halex.campus.core import Campus
from halex.caster.core import CasterAgent
from halex.models.tasks import CasterTaskList, DispatcherTask, DispatcherTaskList

DUMMY_EXPERTS_DIR = str(Path(__file__).parent.parent / "data" / "dummy_experts")


@pytest.fixture
def campus(mock_model):
    return Campus(
        global_task="Write poems.",
        expert_save_dir=DUMMY_EXPERTS_DIR,
        learner_model=mock_model,
        reward_model=mock_model,
        strategy_model=mock_model,
        task_generator_model=mock_model,
    )


def test_is_agent_instance(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    assert isinstance(caster, Agent)


def test_output_schema_is_caster_task_list(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    assert caster.output_schema == CasterTaskList


def test_training_pass_carries_train_new_expert_tool(mock_model, campus):
    """The tool moved off the CasterAgent: it lives on the ephemeral phase-1
    trainer agent, where tool calls actually execute."""
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)

    with patch("halex.caster.core.Agent") as MockAgent:
        prepared = caster._train_missing_experts("some task context")

    tool_names = [t.__name__ for t in MockAgent.call_args.kwargs["tools"]]
    assert tool_names == ["train_new_expert"]
    assert prepared == []  # tool never invoked -> nothing prepared


def test_train_tool_delegates_to_campus_and_collects_names(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)

    with (
        patch("halex.caster.core.Agent") as MockAgent,
        patch.object(
            Campus, "train_new_expert", return_value="new_expert"
        ) as mock_train,
    ):

        def invoke_tool(*args, **kwargs):
            tool = MockAgent.call_args.kwargs["tools"][0]
            tool(
                expert_task="Write haikus.",
                expert_name="New Expert",
                short_description="Haiku specialist.",
                closest_existing_expert="none",
            )

        MockAgent.return_value.run.side_effect = invoke_tool
        prepared = caster._train_missing_experts("some task context")

    mock_train.assert_called_once()
    assert prepared == ["new_expert"]


def test_train_tool_queues_and_trains_all_requests_in_one_batch(mock_model, campus):
    """Tool calls only queue; the queued experts train together (in
    parallel) after the trainer agent finishes."""
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    replies = []

    with (
        patch("halex.caster.core.Agent") as MockAgent,
        patch.object(
            Campus,
            "train_new_experts",
            side_effect=lambda reqs: [r.expert_name.lower() for r in reqs],
        ) as mock_batch,
        patch.object(Campus, "train_new_expert") as mock_single,
    ):

        def invoke_tool(*args, **kwargs):
            tool = MockAgent.call_args.kwargs["tools"][0]
            for name, closest in [
                ("space_poet", "none"),
                ("autumn_poet", "none"),
                ("nature_poem_specialist", "nature_poem_writer"),
            ]:
                replies.append(
                    tool(
                        expert_task="t",
                        expert_name=name,
                        short_description="d",
                        closest_existing_expert=closest,
                    )
                )
            # Nothing trains while the agent is still running.
            mock_batch.assert_not_called()

        MockAgent.return_value.run.side_effect = invoke_tool
        caster._train_missing_experts("some task context")

    mock_single.assert_not_called()
    mock_batch.assert_called_once()
    assert len(mock_batch.call_args.args[0]) == 3
    assert "queued for training" in replies[0]
    assert "Reusing existing expert 'nature_poem_writer'" in replies[2]


def test_default_multi_expert_mode_false(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    assert caster.multi_expert_mode is False


def test_multi_expert_mode_true(mock_model, campus):
    caster = CasterAgent(
        model=mock_model,
        global_task="Write poems.",
        campus=campus,
        multi_expert_mode=True,
    )
    assert caster.multi_expert_mode is True


def test_update_system_message_sets_message(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    caster.update_system_message()
    assert caster.system_message
    assert len(caster.system_message) > 0


def test_update_system_message_contains_global_task(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    caster.update_system_message()
    assert "Write poems" in caster.system_message


def test_update_system_message_contains_expert_names(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    caster.update_system_message()
    experts = campus.get_experts()
    for expert in experts:
        assert expert.name in caster.system_message


def test_update_system_message_single_mode_prompt(mock_model, campus):
    caster = CasterAgent(
        model=mock_model,
        global_task="Write poems.",
        campus=campus,
        multi_expert_mode=False,
    )
    caster.update_system_message()
    assert "SINGLE-EXPERT MODE" in caster.system_message


def test_update_system_message_multi_mode_prompt(mock_model, campus):
    caster = CasterAgent(
        model=mock_model,
        global_task="Write poems.",
        campus=campus,
        multi_expert_mode=True,
    )
    caster.update_system_message()
    assert "MULTI-EXPERT MODE" in caster.system_message


def test_global_task_stored(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    assert caster.global_task == "Write poems."


def test_campus_stored(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    assert caster.campus is campus


def test_run_calls_update_system_message_before_delegating(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    call_order = []

    with (
        patch.object(caster, "_train_missing_experts", return_value=[]),
        patch.object(
            caster,
            "update_system_message",
            side_effect=lambda **kw: call_order.append("update"),
        ),
        patch.object(
            Agent,
            "run",
            side_effect=lambda *a, **kw: call_order.append("agent_run")
            or MagicMock(),
        ),
    ):
        caster.run("write a poem")

    assert "update" in call_order
    assert "agent_run" in call_order
    assert call_order.index("update") < call_order.index("agent_run")


def test_run_renders_task_list_input_as_xml(mock_model, campus):
    """The workflow hands over a Pydantic DispatcherTaskList; both LLM passes
    must receive it as pipeline-standard XML, not as Python repr."""
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)
    task_list = DispatcherTaskList(
        task_list=[DispatcherTask(task_id="T1", description="Write a poem.")]
    )
    seen = {}

    with (
        patch.object(
            caster,
            "_train_missing_experts",
            side_effect=lambda ctx: seen.update(trainer_input=ctx) or [],
        ),
        patch.object(
            Agent,
            "run",
            side_effect=lambda *a, **kw: seen.update(agent_input=a[0]) or MagicMock(),
        ),
    ):
        caster.run(task_list)

    for received in (seen["trainer_input"], seen["agent_input"]):
        assert received.startswith("<tasks>")
        assert "<task_id>T1</task_id>" in received
        assert "DispatcherTask" not in received  # no Python repr leakage


def test_update_system_message_lists_prepared_experts(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)

    caster.update_system_message(recently_prepared=["haiku_expert", "ode_expert"])

    assert "EXPERTS PREPARED FOR THIS REQUEST" in caster.system_message
    assert "haiku_expert" in caster.system_message
    assert "ode_expert" in caster.system_message


def test_update_system_message_without_prepared_experts(mock_model, campus):
    caster = CasterAgent(model=mock_model, global_task="Write poems.", campus=campus)

    caster.update_system_message()

    assert "EXPERTS PREPARED FOR THIS REQUEST" not in caster.system_message
