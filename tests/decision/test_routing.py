from unittest.mock import MagicMock, patch

import pytest
from agno.workflow import Step, StepInput, StepOutput

from halex.campus.core import Campus
from halex.caster.core import CasterAgent, NewExpertSpec
from halex.decision.reward import CriteriaRewardAgent, DecisionRewardAgent
from halex.decision.routing import select_experts
from halex.models.tasks import CasterTaskList, DispatcherTask, DispatcherTaskList
from tests.decision.fake_system_one import fake_decision_model


def _p_nature_fits(state, q):
    if "'nature_poem_writer'" in q["instructions"]:
        return 0.92 if "ocean" in state["sub_task"] else 0.3
    if "'general_poem_writer'" in q["instructions"]:
        return 0.6
    return 0.1


@pytest.fixture
def pool_dir(tmp_path, dummy_experts):
    """Exactly the three dummy experts (the shared fixture dir may also hold
    experts left over from live-API runs)."""
    for expert in dummy_experts:
        expert.to_yaml(str(tmp_path / expert.name))
    return tmp_path


def _campus(mock_model, save_dir, **kwargs) -> Campus:
    return Campus(
        global_task="Poem writing",
        expert_save_dir=str(save_dir),
        learner_model=mock_model,
        reward_model=mock_model,
        strategy_model=mock_model,
        task_generator_model=mock_model,
        **kwargs,
    )


def _tasks(*descriptions) -> DispatcherTaskList:
    return DispatcherTaskList(
        task_list=[
            DispatcherTask(task_id=f"T{i + 1}", description=d)
            for i, d in enumerate(descriptions)
        ]
    )


def test_select_experts_threshold_order_and_cap():
    probs = {"a": 0.4, "b": 0.9, "c": 0.7, "d": 0.7}
    assert select_experts(probs, 0.5, 1) == ["b"]
    assert select_experts(probs, 0.5, 3) == ["b", "c", "d"]
    assert select_experts(probs, 0.95, 3) == []
    assert select_experts({}, 0.5, 3) == []


def test_single_mode_reuses_best_fitting_expert(mock_model, pool_dir):
    requests = []
    caster = CasterAgent(
        model=mock_model,
        campus=_campus(mock_model, pool_dir),
        global_task="Poem writing",
        decision_model=fake_decision_model(_p_nature_fits, requests),
        fit_threshold=0.5,
    )

    out = caster.run(input=_tasks("Write a poem about the deep ocean."))

    assert isinstance(out.content, CasterTaskList)
    assert out.content.task_list[0].agent_ids == ["nature_poem_writer"]
    # one call scoring all three experts independently
    [(_, body)] = requests
    assert len(body["questions"]) == 3
    [decision] = caster.routing_decisions
    assert decision.trained_new is None
    assert decision.probabilities["nature_poem_writer"] == 0.92


def test_multi_mode_assigns_all_fitting_experts(mock_model, pool_dir):
    caster = CasterAgent(
        model=mock_model,
        campus=_campus(mock_model, pool_dir),
        global_task="Poem writing",
        multi_expert_mode=True,
        decision_model=fake_decision_model(_p_nature_fits),
    )
    out = caster.run(input=_tasks("Write a poem about the deep ocean."))
    assert out.content.task_list[0].agent_ids == [
        "nature_poem_writer",
        "general_poem_writer",
    ]


def test_trains_new_expert_when_nothing_reaches_threshold(mock_model, pool_dir):
    campus = _campus(mock_model, pool_dir)
    caster = CasterAgent(
        model=mock_model,
        campus=campus,
        global_task="Poem writing",
        decision_model=fake_decision_model(_p_nature_fits),
        fit_threshold=0.8,
    )
    spec = NewExpertSpec(
        expert_name="space_poem_writer",
        short_description="Writes poems about space.",
        expert_task="Write poems about space.",
    )
    with (
        patch.object(caster, "_specify_new_expert", return_value=spec),
        patch.object(
            Campus, "train_new_expert", return_value="space_poem_writer"
        ) as train,
    ):
        out = caster.run(input=_tasks("Write a poem about black holes."))

    train.assert_called_once_with(
        expert_name="space_poem_writer",
        expert_task="Write poems about space.",
        description="Writes poems about space.",
        closest_existing_expert="none",
    )
    assert out.content.task_list[0].agent_ids == ["space_poem_writer"]
    assert caster.routing_decisions[0].trained_new == "space_poem_writer"


def test_empty_pool_trains_without_decision_call(mock_model, tmp_path):
    requests = []
    caster = CasterAgent(
        model=mock_model,
        campus=_campus(mock_model, save_dir=tmp_path),
        global_task="Poem writing",
        decision_model=fake_decision_model(lambda s, q: 1.0, requests),
    )
    spec = NewExpertSpec(expert_name="x", short_description="d", expert_task="t")
    with (
        patch.object(caster, "_specify_new_expert", return_value=spec),
        patch.object(Campus, "train_new_expert", return_value="x"),
    ):
        out = caster.run(input=_tasks("anything"))
    assert out.content.task_list[0].agent_ids == ["x"]
    assert requests == []


def test_caster_output_flows_through_workflow_step(mock_model, pool_dir):
    caster = CasterAgent(
        model=mock_model,
        campus=_campus(mock_model, pool_dir),
        global_task="Poem writing",
        decision_model=fake_decision_model(_p_nature_fits),
    )
    tasks = _tasks("Write a poem about the deep ocean.")
    step = Step(name="cast", agent=caster)

    step_output = step.execute(StepInput(
            input="request",
            previous_step_outputs={"dispatch": StepOutput(content=tasks)},
        ))

    assert isinstance(step_output.content, CasterTaskList)
    assert step_output.content.task_list[0].agent_ids == ["nature_poem_writer"]
    assert step_output.content.task_list[0].task_id == "T1"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("llm", None), ("llm_criteria", CriteriaRewardAgent), ("decision", DecisionRewardAgent)],
)
def test_campus_installs_reward_agent_for_mode(mock_model, pool_dir, mode, expected):
    campus = _campus(
        mock_model,
        pool_dir,
        reward_mode=mode,
        decision_model=fake_decision_model(lambda s, q: 0.5),
    )
    learner = MagicMock()
    original = learner.reward_agent
    campus._install_reward_agent(learner, MagicMock(criteria_by_task={"t": ["c"]}))
    if expected is None:
        assert learner.reward_agent is original
    else:
        assert isinstance(learner.reward_agent, expected)
        assert learner.reward_agent.criteria_by_task == {"t": ["c"]}


def _spec(name: str) -> NewExpertSpec:
    return NewExpertSpec(
        expert_name=name, short_description="d", expert_task="Write poems."
    )


def _unfit_caster(mock_model, pool_dir) -> CasterAgent:
    return CasterAgent(
        model=mock_model,
        campus=_campus(mock_model, pool_dir),
        global_task="Poem writing",
        decision_model=fake_decision_model(lambda s, q: 0.1),
        fit_threshold=0.5,
    )


def test_existing_name_from_llm_is_retried_with_feedback(mock_model, pool_dir):
    caster = _unfit_caster(mock_model, pool_dir)
    with (
        patch.object(
            caster,
            "_specify_new_expert",
            side_effect=[_spec("General Poem Writer"), _spec("haiku_writer")],
        ) as specify,
        patch.object(Campus, "train_new_expert", return_value="haiku_writer") as train,
    ):
        out = caster.run(input=_tasks("Write a haiku."))

    assert specify.call_count == 2
    assert specify.call_args.kwargs["taken_names"] == ["general_poem_writer"]
    assert train.call_args.kwargs["expert_name"] == "haiku_writer"
    assert out.content.task_list[0].agent_ids == ["haiku_writer"]
    assert caster.routing_decisions[0].trained_new == "haiku_writer"


def test_existing_name_falls_back_to_suffix(mock_model, pool_dir):
    caster = _unfit_caster(mock_model, pool_dir)
    with (
        patch.object(
            caster,
            "_specify_new_expert",
            return_value=_spec("general_poem_writer"),
        ) as specify,
        patch.object(
            Campus, "train_new_expert", return_value="general_poem_writer_2"
        ) as train,
    ):
        caster.run(input=_tasks("Write a haiku."))

    assert specify.call_count == 3  # first try + 2 retries
    assert train.call_args.kwargs["expert_name"] == "general_poem_writer_2"
    assert caster.routing_decisions[0].trained_new == "general_poem_writer_2"


def test_trained_new_not_set_when_campus_reuses(mock_model, pool_dir):
    caster = _unfit_caster(mock_model, pool_dir)
    with (
        patch.object(caster, "_specify_new_expert", return_value=_spec("haiku_writer")),
        patch.object(Campus, "train_new_expert", return_value="nature_poem_writer"),
    ):
        out = caster.run(input=_tasks("Write a haiku."))

    assert out.content.task_list[0].agent_ids == ["nature_poem_writer"]
    assert caster.routing_decisions[0].trained_new is None


def test_unfit_subtasks_train_their_experts_in_parallel(mock_model, pool_dir):
    caster = _unfit_caster(mock_model, pool_dir)
    with (
        patch.object(
            caster,
            "_specify_new_expert",
            side_effect=[_spec("black_hole_poet"), _spec("autumn_poet")],
        ),
        patch.object(
            Campus, "train_new_experts", side_effect=lambda reqs: [r.expert_name for r in reqs]
        ) as train_batch,
    ):
        out = caster.run(input=_tasks("Black hole poem.", "Autumn poem."))

    # One batch with both experts, not two sequential trainings.
    train_batch.assert_called_once()
    assert [r.expert_name for r in train_batch.call_args.args[0]] == [
        "black_hole_poet",
        "autumn_poet",
    ]
    assert [t.agent_ids for t in out.content.task_list] == [
        ["black_hole_poet"],
        ["autumn_poet"],
    ]
    assert [d.trained_new for d in caster.routing_decisions] == [
        "black_hole_poet",
        "autumn_poet",
    ]


def test_queued_expert_is_reused_by_later_subtask(mock_model, pool_dir):
    """An expert queued for T1 is a routing candidate for T2, as a trained
    one was when training happened inline."""

    def p_yes(state, q):
        return 0.9 if "'space_poet'" in q["instructions"] else 0.1

    caster = CasterAgent(
        model=mock_model,
        campus=_campus(mock_model, pool_dir),
        global_task="Poem writing",
        decision_model=fake_decision_model(p_yes),
        fit_threshold=0.5,
    )
    with (
        patch.object(caster, "_specify_new_expert", return_value=_spec("space_poet")) as specify,
        patch.object(Campus, "train_new_expert", return_value="space_poet") as train,
    ):
        out = caster.run(input=_tasks("Black hole poem.", "Pulsar poem."))

    specify.assert_called_once()
    train.assert_called_once()
    assert [t.agent_ids for t in out.content.task_list] == [["space_poet"], ["space_poet"]]
    assert [d.trained_new for d in caster.routing_decisions] == ["space_poet", None]


def test_queued_names_are_taken_for_later_specs(mock_model, pool_dir):
    caster = _unfit_caster(mock_model, pool_dir)
    with (
        patch.object(
            caster,
            "_specify_new_expert",
            side_effect=[_spec("poet"), _spec("poet"), _spec("autumn_poet")],
        ) as specify,
        patch.object(Campus, "train_new_expert", side_effect=lambda **kw: kw["expert_name"]),
    ):
        out = caster.run(input=_tasks("Black hole poem.", "Autumn poem."))

    assert specify.call_count == 3
    assert specify.call_args.kwargs["taken_names"] == ["poet"]
    assert [t.agent_ids for t in out.content.task_list] == [["poet"], ["autumn_poet"]]
