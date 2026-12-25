import logging
from collections.abc import Iterator
from dataclasses import asdict
from typing import Literal, get_args

# Attached before the submodule imports below so that no record emitted
# during import can reach Python's last-resort stderr handler.
logging.getLogger(__name__).addHandler(logging.NullHandler())

from halex.assembler.core import Assembler
from halex.log_setup import enable_verbose_logging
from halex.debug_trace import install_llm_request_logging, trace_methods
from halex.runtime.core import Runtime
from halex.campus.core import Campus, RewardMode
from halex.decision import DEFAULT_FIT_THRESHOLD, DecisionModel
from halex.decision.client import DEFAULT_BASE_URL
from agno.models.base import Model
from agno.run.workflow import WorkflowRunOutput
from halex.models.step_identifier import STEP_IDENTIFIER
from halex.models.tasks import RuntimeTaskList

from agno.workflow import Step, StepOutput, Workflow

from halex.caster.core import CasterAgent
from halex.dispatcher.core import DispatcherAgent


CasterMode = Literal["llm", "decision"]

# Logs every LLM request/response at DEBUG on "halex.llm"; a no-op (one level
# check) otherwise. Installed here so it also works when DEBUG is enabled
# through the logging config instead of verbose=True.
install_llm_request_logging()


def _check_decision_model_config(decision_model: DecisionModel) -> None:
    """Fail at construction, not on the first routing call, if the decision
    model cannot authenticate. A local Kev server (non-default base URL) may
    run without a key, so the key is only required for the TypeSafe API."""
    if not decision_model.base_url:
        raise ValueError(
            "Decision model has no base URL. Set TYPESAFE_BASE_URL or pass base_url."
        )
    if not decision_model.model:
        raise ValueError(
            "Decision model has no model name. Set TYPESAFE_DEFAULT_MODEL or pass model."
        )
    if (
        decision_model.base_url.rstrip("/") == DEFAULT_BASE_URL
        and not decision_model.api_key
    ):
        raise ValueError(
            "TYPESAFE_API_KEY is not set. The decision caster/reward modes need it "
            f"to call {DEFAULT_BASE_URL}. Set the environment variable or pass "
            "decision_model=DecisionModel(api_key=...)."
        )


@trace_methods
class HALEX(Workflow):

    def __init__(
        self,
        model: Model,
        global_task: str,
        expert_save_dir: str,
        multi_expert_mode=False,
        verbose: bool = False,
        log_file: str | None = "halex.log",
        caster: CasterMode = "llm",
        reward: RewardMode = "llm",
        decision_model: DecisionModel | None = None,
        fit_threshold: float = DEFAULT_FIT_THRESHOLD,
        max_parallel_training: int | None = None,
        **kwargs,
    ):
        """
        Args:
            caster: "llm" routes sub-tasks with the LLM (baseline);
                "decision" routes them with the decision model.
            reward: "llm" (baseline), "llm_criteria" (LLM reward that sees
                the generated evaluation criteria) or "decision" (decision
                model grades against the criteria).
            decision_model: Jev/Kev client. Created from the TYPESAFE_*
                environment variables if a decision mode is used without one.
            fit_threshold: Minimum P(fit) for the decision Caster to reuse an
                expert; below it for every expert, a new one is trained.
            max_parallel_training: How many missing experts may train at the
                same time (None = all of them). Lower it if the model
                provider rate-limits you.
        """
        super().__init__(**kwargs)

        if verbose:
            enable_verbose_logging(log_file)

        if caster not in get_args(CasterMode):
            raise ValueError(
                f"Invalid caster mode {caster!r}; expected one of {get_args(CasterMode)}."
            )
        if reward not in get_args(RewardMode):
            raise ValueError(
                f"Invalid reward mode {reward!r}; expected one of {get_args(RewardMode)}."
            )

        if (caster == "decision" or reward == "decision") and decision_model is None:
            decision_model = DecisionModel()
        if decision_model is not None:
            _check_decision_model_config(decision_model)
        self.decision_model = decision_model

        self.campus = Campus(
            global_task=global_task,
            expert_save_dir=expert_save_dir,
            learner_model=model,
            reward_model=model,
            strategy_model=model,
            task_generator_model=model,
            reward_mode=reward,
            decision_model=decision_model,
            max_parallel_training=max_parallel_training,
        )

        self.caster_agent: CasterAgent = CasterAgent(
            model=model,
            global_task=global_task,
            campus=self.campus,
            multi_expert_mode=multi_expert_mode,
            decision_model=decision_model if caster == "decision" else None,
            fit_threshold=fit_threshold,
        )

        self.dispatcher_agent: DispatcherAgent = DispatcherAgent(model=model)

        self.runtime: Runtime = Runtime(model=model, expert_save_dir=expert_save_dir)

        self.assembler = Assembler(model=model)

        self.name = "HALEX Pipeline"
        # on_error="fail": every step needs the previous step's typed output.
        # agno's default ("skip") hands the next step an error string instead,
        # which hides the real error behind "'str' object has no attribute
        # 'task_list'" in every later step.
        self.steps = [
            Step(
                name=STEP_IDENTIFIER.DISPATCH,
                agent=self.dispatcher_agent,
                on_error="fail",
            ),
            # Casting may train experts for minutes each. One retry is enough
            # for a flaky call; agno's default of 3 retrained (and failed) the
            # same expert four times in a row.
            Step(
                name=STEP_IDENTIFIER.CAST,
                agent=self.caster_agent,
                max_retries=1,
                on_error="fail",
            ),
            Step(
                name=STEP_IDENTIFIER.RUNTIME,
                executor=self.runtime.runtime,
                on_error="fail",
            ),
            Step(
                name=STEP_IDENTIFIER.ASSEMBLE,
                executor=self.assembler.assemble,
                on_error="fail",
            ),
        ]

    def run(self, *args, **kwargs):
        output = super().run(*args, **kwargs)

        # Attach the experts that actually executed to the run's metadata, so
        # callers can inspect casting decisions without digging through
        # step_results. content stays the clean assembled answer.
        if isinstance(output, WorkflowRunOutput):
            output.metadata = {
                **(output.metadata or {}),
                **HALEX._collect_used_experts(output),
            }
            if self.caster_agent.decision_model is not None:
                output.metadata["routing_decisions"] = [
                    asdict(d) for d in self.caster_agent.routing_decisions
                ]

        return output

    @staticmethod
    def _iter_step_outputs(output: WorkflowRunOutput) -> Iterator[StepOutput]:
        for item in output.step_results or []:
            if isinstance(item, list):
                yield from item
            else:
                yield item

    @staticmethod
    def _collect_used_experts(output: WorkflowRunOutput) -> dict:
        experts_by_task: dict[str, list[str]] = {}

        for step in HALEX._iter_step_outputs(output):
            # Identify the runtime step by its content type rather than its
            # name, so this keeps working regardless of step ordering.
            if isinstance(step.content, RuntimeTaskList):
                for task in step.content.task_list:
                    experts_by_task[task.task_id] = list(task.agent_ids)
                break

        used_experts = sorted(
            {agent_id for ids in experts_by_task.values() for agent_id in ids}
        )
        return {"used_experts": used_experts, "experts_by_task": experts_by_task}
