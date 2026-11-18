import logging
from collections.abc import Iterator
from dataclasses import asdict
from typing import Literal

# Attached before the submodule imports below so that no record emitted
# during import can reach Python's last-resort stderr handler.
logging.getLogger(__name__).addHandler(logging.NullHandler())

from halex.assembler.core import Assembler
from halex.log_setup import enable_verbose_logging
from halex.runtime.core import Runtime
from halex.campus.core import Campus, RewardMode
from halex.decision import DEFAULT_FIT_THRESHOLD, DecisionModel
from agno.models.base import Model
from agno.run.workflow import WorkflowRunOutput
from halex.models.step_identifier import STEP_IDENTIFIER
from halex.models.tasks import RuntimeTaskList

from agno.workflow import Step, StepOutput, Workflow

from halex.caster.core import CasterAgent
from halex.dispatcher.core import DispatcherAgent


CasterMode = Literal["llm", "decision"]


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
        """
        super().__init__(**kwargs)

        if verbose:
            enable_verbose_logging(log_file)

        if (caster == "decision" or reward == "decision") and decision_model is None:
            decision_model = DecisionModel()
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
        self.steps = [
            Step(name=STEP_IDENTIFIER.DISPATCH, agent=self.dispatcher_agent),
            Step(name=STEP_IDENTIFIER.CAST, agent=self.caster_agent),
            Step(name=STEP_IDENTIFIER.RUNTIME, executor=self.runtime.runtime),
            Step(name=STEP_IDENTIFIER.ASSEMBLE, executor=self.assembler.assemble),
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
