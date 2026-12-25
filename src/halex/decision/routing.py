"""Expert routing with a decision model (decision-model Caster).

For every existing expert the decision model answers one yes/no question —
does this expert fit the sub-task? — and returns P(yes). Experts are scored
independently, so a probability does not depend on the size of the pool. A
new expert is needed when no expert reaches ``fit_threshold`` (or the pool is
empty). The threshold only makes sense for calibrated probabilities, so it is
a parameter to be chosen after measuring calibration.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from halex.debug_trace import traced
from halex.decision.client import DecisionModel, NoulQuestion

logger = logging.getLogger(__name__)

DEFAULT_FIT_THRESHOLD = 0.5


@dataclass
class RoutingDecision:
    """Outcome of routing one sub-task — logged for evaluating RQ1."""

    task_id: str
    task_description: str
    probabilities: dict[str, float]
    assigned: list[str] = field(default_factory=list)
    trained_new: str | None = None


class RoutableExpert(Protocol):
    """What routing needs from an expert: trained (``ExpertConfig``) or only
    queued for training."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...


def fit_question(expert: RoutableExpert) -> NoulQuestion:
    return NoulQuestion(
        instructions=(
            f"Is the expert '{expert.name}' a suitable specialist to handle "
            f"the sub-task? Expert description: {expert.description}"
        ),
        true=(
            "The expert's specialty covers the theme, domain and kind of "
            "output the sub-task requires."
        ),
        false=(
            "The expert is unrelated to the sub-task, or too generic or too "
            "narrow for its specific theme."
        ),
    )


@traced
def score_experts(
    decision_model: DecisionModel,
    global_task: str,
    sub_task: str,
    experts: Sequence[RoutableExpert],
) -> dict[str, float]:
    """P(expert fits sub_task) for every expert, in one decision call."""
    if not experts:
        return {}
    return decision_model.nouls(
        state={"global_task": global_task, "sub_task": sub_task},
        questions={e.name: fit_question(e) for e in experts},
        purpose="routing",
    )


@traced
def select_experts(
    probabilities: dict[str, float],
    fit_threshold: float,
    max_experts: int,
) -> list[str]:
    """Experts at or above the threshold, best first, at most max_experts.
    Empty means: no fitting expert exists, train a new one."""
    fitting = [
        (name, p) for name, p in probabilities.items() if p >= fit_threshold
    ]
    fitting.sort(key=lambda item: (-item[1], item[0]))
    return [name for name, _ in fitting[:max_experts]]
