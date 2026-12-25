import copy
import logging
import os
import time
from dataclasses import dataclass
from functools import wraps
from typing import Annotated

from agno.agent import Agent
from agno.models.base import Model
from agno.run.agent import RunOutput
from pydantic import BaseModel, Field

from halex.campus.core import Campus, ExpertTrainingRequest
from halex.caster.prompts import (
    build_casting_prompt,
    build_new_expert_spec_prompt,
    build_training_prompt,
)
from halex.debug_trace import trace_methods
from halex.decision.client import DecisionModel
from halex.decision.routing import (
    DEFAULT_FIT_THRESHOLD,
    RoutingDecision,
    score_experts,
    select_experts,
)

from halex.models.tasks import (
    CasterTask,
    CasterTaskList,
    DispatcherTask,
    DispatcherTaskList,
)

logger = logging.getLogger(__name__)


MAX_NEW_EXPERT_NAME_RETRIES = 2


def _normalize_expert_name(name: str) -> str:
    """Same normalization the Campus applies to expert names."""
    return name.replace(" ", "_").lower()


class NewExpertSpec(BaseModel):
    expert_name: Annotated[str, Field(description="snake_case ID of the new expert.")]
    short_description: Annotated[
        str, Field(description="One-line description of the expert's specialty.")
    ]
    expert_task: Annotated[
        str, Field(description="Task the expert must master, for its whole theme.")
    ]


@dataclass(frozen=True)
class PendingExpert:
    """An expert queued for training during decision routing. It is scored
    like a trained expert (by name and description), so a later sub-task can
    reuse it instead of queuing a near-duplicate."""

    name: str
    description: str
    expert_task: str


@trace_methods
class CasterAgent(Agent):

    campus: Campus
    global_task: str
    model: Model
    multi_expert_mode: bool
    decision_model: DecisionModel | None
    fit_threshold: float
    max_experts_per_task: int
    routing_decisions: list[RoutingDecision]

    @wraps(Agent.__init__)
    def __init__(
        self,
        model: Model,
        campus: Campus,
        global_task: str,
        multi_expert_mode: bool = False,
        decision_model: DecisionModel | None = None,
        fit_threshold: float = DEFAULT_FIT_THRESHOLD,
        max_experts_per_task: int = 3,
        **kwargs,
    ):
        """With a ``decision_model``, routing is done by the decision model
        (one yes/no fit question per expert) instead of the LLM; the LLM only
        specifies new experts when no expert reaches ``fit_threshold``. In
        multi-expert mode, all fitting experts (best first, at most
        ``max_experts_per_task``) are assigned."""
        super().__init__()

        self.model = model
        # Phase-2 (assignment) is schema-constrained and carries NO tools:
        # strict structured output and native tool-calling cannot coexist in a
        # single model call, so training is done separately in phase-1.
        self.output_schema = CasterTaskList
        self.campus = campus
        self.global_task = global_task
        self.multi_expert_mode = multi_expert_mode
        self.decision_model = decision_model
        self.fit_threshold = fit_threshold
        self.max_experts_per_task = max_experts_per_task
        # Decisions of the most recent run (reset on every run).
        self.routing_decisions = []

    def _expert_repr(self) -> str:
        experts = self.campus.get_experts()
        return "\n".join(
            f"<expert>\n\t<id>{e.name}</id>\n\t<description>{e.description}</description>\n</expert>"
            for e in experts
        )

    def _train_missing_experts(self, task_context: str) -> list[str]:
        """Phase 1: a tool-enabled agent (no output_schema) that trains any
        experts the tasks require but the campus doesn't have yet. Tool calls
        actually execute here, unlike in the schema-constrained assignment
        pass where the model can only emit the CasterTaskList JSON.

        The tool only queues training requests; all queued experts are
        trained in parallel once the agent is done.

        Returns the normalized names of the experts prepared for this request
        (freshly trained or confirmed to already exist)."""

        requests: list[ExpertTrainingRequest] = []

        def train_new_expert(
            expert_task: str,
            expert_name: str,
            short_description: str,
            closest_existing_expert: str | None,
        ) -> str:
            """Train a new expert. Before calling, check the available experts.

            Args:
                expert_task: Task the expert must master.
                expert_name: Name for the new expert (becomes its ID).
                short_description: One-line description for later assignment.
                closest_existing_expert: Exact ID of an expert from the
                    <experts> list that can cover this task, or "none".
                    Naming an expert means it will be REUSED — no training
                    happens. Training requires an explicit "none".
            """
            closest_existing_expert = closest_existing_expert or "none"
            logger.info(
                "Requesting new expert: %s (closest existing: %s)",
                expert_name,
                closest_existing_expert,
            )
            requested = _normalize_expert_name(expert_name)
            closest = _normalize_expert_name(closest_existing_expert)
            if closest != "none" and self.campus.has_expert(closest):
                reused = closest
            elif self.campus.has_expert(requested):
                reused = requested
            else:
                reused = None
            requests.append(
                ExpertTrainingRequest(
                    expert_name=expert_name,
                    expert_task=expert_task,
                    description=short_description,
                    closest_existing_expert=closest_existing_expert,
                )
            )
            if reused is not None and reused != requested:
                return (
                    f"Reusing existing expert '{reused}' instead of training "
                    f"'{requested}'. Assign '{reused}'."
                )
            if reused is not None:
                return f"Expert '{reused}' is available."
            return f"Expert '{requested}' is queued for training and will be available."

        trainer = Agent(
            model=copy.deepcopy(self.model),
            system_message=build_training_prompt(
                global_task=self.global_task,
                available_experts=self._expert_repr(),
                multi_expert_mode=self.multi_expert_mode,
            ),
            tools=[train_new_expert],
        )
        logger.debug(
            "Caster training-pass system prompt:\n%s", trainer.system_message
        )
        trainer.run(input=task_context)

        # Reuse checks repeat in the Campus, so already-existing experts
        # return immediately; the rest train in parallel.
        prepared: list[str] = []
        for name in self.campus.train_new_experts(requests):
            if name not in prepared:
                prepared.append(name)
        return prepared

    def _ensure_assigned_experts_exist(self, task_list: CasterTaskList) -> None:
        """Safety net: if the assignment pass names an expert that was never
        trained, train it on demand so the Runtime never fails to load its
        config. Keeps a full benchmark run from aborting on a single stray id."""
        save_dir = self.campus.expert_save_dir
        checked: set[str] = set()
        requests: list[ExpertTrainingRequest] = []

        for task in task_list.task_list:
            for agent_id in task.agent_ids:
                if agent_id in checked:
                    continue
                checked.add(agent_id)
                path: str = os.path.join(save_dir, agent_id + ".yaml")
                if not os.path.exists(path):
                    logger.warning(
                        f"Assigned expert '{agent_id}' was not trained; "
                        f"training it now as a fallback."
                    )
                    requests.append(
                        ExpertTrainingRequest(
                            expert_name=agent_id,
                            expert_task=task.description,
                            description=f"Fallback expert for: {task.description[:120]}",
                        )
                    )

        self.campus.train_new_experts(requests)

    def update_system_message(self, recently_prepared: list[str] | None = None):
        self.system_message = build_casting_prompt(
            global_task=self.global_task,
            available_experts=self._expert_repr(),
            multi_expert_mode=self.multi_expert_mode,
        )

        if recently_prepared:
            self.system_message += (
                "\n\n# EXPERTS PREPARED FOR THIS REQUEST:\n"
                "The following experts were just trained (or confirmed available) "
                "specifically for the current tasks. Assign THESE unless a listed "
                "expert is clearly a better fit — do not pick similar-sounding "
                "alternatives over them: " + ", ".join(recently_prepared)
            )

    def _specify_new_expert(
        self,
        sub_task: str,
        taken_names: list[str] | None = None,
        pending_names: list[str] | None = None,
    ) -> NewExpertSpec:
        existing = [e.name for e in self.campus.get_experts()]
        existing += [n for n in pending_names or [] if n not in existing]
        planner = Agent(
            model=copy.deepcopy(self.model),
            system_message=build_new_expert_spec_prompt(self.global_task, existing),
            output_schema=NewExpertSpec,
        )
        prompt = sub_task
        if taken_names:
            prompt += (
                "\n\nYou previously proposed: "
                + ", ".join(taken_names)
                + ". These experts ALREADY EXIST and were judged unfit for this "
                "sub-task. Propose a NEW expert with a different name that is "
                "not in the list of existing experts."
            )
        return NewExpertSpec.model_validate(planner.run(input=prompt).content)

    def _specify_unique_new_expert(
        self, sub_task: str, pending_names: list[str] | None = None
    ) -> NewExpertSpec:
        """Ask for a new expert spec whose name is not taken yet (by an
        existing expert or one already queued for training). The prompt
        forbids taken names, but the LLM may still return one; it is then
        asked again, and as a last resort the name gets a numeric suffix."""
        pending = list(pending_names or [])

        def is_taken(name: str) -> bool:
            return name in pending or self.campus.has_expert(name)

        def specify(taken_names: list[str] | None = None) -> NewExpertSpec:
            return self._specify_new_expert(
                sub_task, taken_names=taken_names, pending_names=pending
            )

        taken: list[str] = []
        spec = specify()
        for _ in range(MAX_NEW_EXPERT_NAME_RETRIES):
            name = _normalize_expert_name(spec.expert_name)
            if not is_taken(name):
                return spec.model_copy(update={"expert_name": name})
            logger.warning(
                "New expert name '%s' already exists — asking for another.", name
            )
            taken.append(name)
            spec = specify(taken_names=taken)

        base = _normalize_expert_name(spec.expert_name)
        name, i = base, 2
        while is_taken(name):
            name, i = f"{base}_{i}", i + 1
        if name != base:
            logger.warning(
                "LLM kept proposing existing expert names — using '%s'.", name
            )
        return spec.model_copy(update={"expert_name": name})

    def _route_task(
        self, task: DispatcherTask, pending: dict[str, PendingExpert]
    ) -> RoutingDecision:
        """Route one sub-task against the trained experts plus those already
        queued for training in this run. If none fits, a new expert is
        specified and added to ``pending``; training happens later, in
        parallel, in ``_run_decision_routing``."""
        experts = [*self.campus.get_experts(), *pending.values()]
        start = time.perf_counter()
        probabilities = score_experts(
            self.decision_model, self.global_task, task.description, experts
        )
        max_experts = self.max_experts_per_task if self.multi_expert_mode else 1
        assigned = select_experts(probabilities, self.fit_threshold, max_experts)
        logger.info(
            "Routing [%s] in %.2fs: %s",
            task.task_id,
            time.perf_counter() - start,
            {k: round(v, 3) for k, v in probabilities.items()},
        )

        decision = RoutingDecision(
            task_id=task.task_id,
            task_description=task.description,
            probabilities=probabilities,
            assigned=assigned,
        )
        if assigned:
            return decision

        # No expert reaches the threshold (or the pool is empty): queue one.
        spec = self._specify_unique_new_expert(
            task.description, pending_names=list(pending)
        )
        pending[spec.expert_name] = PendingExpert(
            name=spec.expert_name,
            description=spec.short_description,
            expert_task=spec.expert_task,
        )
        logger.info(
            "Routing [%s]: no expert fits — queued new expert '%s' for training",
            task.task_id,
            spec.expert_name,
        )
        decision.trained_new = spec.expert_name
        decision.assigned = [spec.expert_name]
        return decision

    def _train_pending_experts(
        self, pending: dict[str, PendingExpert], decisions: list[RoutingDecision]
    ) -> None:
        """Train every queued expert in parallel, then point the decisions at
        the names the Campus returned (it may reuse an existing expert
        instead of training)."""
        queued = list(pending.values())
        existed = {p.name for p in queued if self.campus.has_expert(p.name)}
        names = self.campus.train_new_experts(
            [
                ExpertTrainingRequest(
                    expert_name=p.name,
                    expert_task=p.expert_task,
                    description=p.description,
                    closest_existing_expert="none",
                )
                for p in queued
            ]
        )
        resolved = {p.name: name for p, name in zip(queued, names)}

        for decision in decisions:
            decision.assigned = list(
                dict.fromkeys(resolved.get(n, n) for n in decision.assigned)
            )
            # Only record training that actually happened.
            new = decision.trained_new
            if new is not None and (resolved.get(new) != new or new in existed):
                decision.trained_new = None

    def _run_decision_routing(self, task_context) -> RunOutput:
        """Decision-model Caster: route every sub-task deterministically. Sub-
        tasks are routed in order, and experts queued for one sub-task are
        already candidates for the following ones. All queued experts are
        then trained in parallel before the assignment is returned."""
        if isinstance(task_context, str):
            task_context = DispatcherTaskList.model_validate_json(task_context)
        if not isinstance(task_context, DispatcherTaskList):
            raise TypeError(
                "Decision routing expects a DispatcherTaskList, got "
                f"{type(task_context).__name__}"
            )

        self.routing_decisions = []
        pending: dict[str, PendingExpert] = {}
        for task in task_context.task_list:
            self.routing_decisions.append(self._route_task(task, pending))

        if pending:
            self._train_pending_experts(pending, self.routing_decisions)

        cast_tasks: list[CasterTask] = []
        for task, decision in zip(task_context.task_list, self.routing_decisions):
            cast_tasks.append(
                CasterTask(**task.model_dump(), agent_ids=decision.assigned)
            )
            logger.info("Cast [%s] -> experts %s", task.task_id, decision.assigned)

        return RunOutput(
            agent_id=self.id,
            agent_name=self.name,
            content=CasterTaskList(task_list=cast_tasks),
            content_type=CasterTaskList.__name__,
        )

    @wraps(Agent.run)
    def run(self, *args, **kwargs):
        if kwargs.get("stream"):
            raise NotImplementedError(
                "CasterAgent does not support streaming runs yet."
            )
        task_context = kwargs.get("input")
        if task_context is None and args:
            task_context = args[0]

        if self.decision_model is not None:
            logger.debug("Caster input (decision routing):\n%s", task_context)
            return self._run_decision_routing(task_context)

        # The workflow hands the task list over as a Pydantic model, which
        # would reach the LLM as Python repr. Render it as the same XML
        # format used everywhere else in the pipeline instead.
        if isinstance(task_context, DispatcherTaskList):
            task_context = task_context.to_xml()
            if "input" in kwargs:
                kwargs["input"] = task_context
            elif args:
                args = (task_context, *args[1:])

        logger.debug("Caster input:\n%s", task_context)

        # Phase 1: ensure every needed expert exists (tool calls execute).
        prepared = self._train_missing_experts(str(task_context))

        # Phase 2: assign experts from the now-updated pool (schema output).
        self.update_system_message(recently_prepared=prepared)
        logger.debug("Caster system prompt:\n%s", self.system_message)
        output = super().run(*args, **kwargs)

        # Backstop against the model naming an untrained expert.
        if isinstance(output.content, CasterTaskList):
            self._ensure_assigned_experts_exist(output.content)
            for task in output.content.task_list:
                logger.info("Cast [%s] -> experts %s", task.task_id, task.agent_ids)

        return output

    async def arun(self, *args, **kwargs):
        raise NotImplementedError(
            "CasterAgent does not support async runs yet; use run()."
        )
