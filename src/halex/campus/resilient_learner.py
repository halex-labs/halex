"""FastICRL learner that survives single bad LLM replies.

FastICRL's agents return ``RunOutput.content`` unchecked. When one reply can
not be parsed (e.g. Qwen reasoning until ``max_tokens`` and returning an empty
answer), agno hands back a string and the whole expert training dies with
``'str' object has no attribute 'learning_output'`` — after minutes of work.

Here every structured call is checked and retried (``run_structured``). If a
call still fails, only that one attempt is skipped (no entry in the buffer);
a failed strategy update keeps the previous strategy. Training fails only if
not a single attempt succeeded, since such an expert would have learned
nothing.
"""

import logging
import threading

from agno.models.base import Model
from fasticrl.icrl_learner import ICRLLearner
from fasticrl.learner.core import LearnerAgent
from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.learner.prompts import ICRL_LEARNING_INPUT_PROMPT
from fasticrl.models.attempt import Attempt
from fasticrl.reward.core import RewardAgent
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.reward.prompts import ICRL_REWARD_INPUT_PROMPT
from fasticrl.strategist.core import StrategistAgent
from fasticrl.strategist.models.strategy_output import StrategyOutput
from fasticrl.strategist.prompts import ICRL_STRATEGY_INPUT_PROMPT

from halex.structured_output import StructuredOutputError, run_structured

logger = logging.getLogger(__name__)

DEFAULT_ATTEMPTS = 2


class CheckedLearnerAgent(LearnerAgent):
    def __init__(self, model: Model, attempts: int = DEFAULT_ATTEMPTS, **kwargs):
        super().__init__(model=model, **kwargs)
        self.attempts = attempts

    def generate_learning_output(
        self, buffer_as_xml: str, task: str, task_description: str, strategy: str
    ) -> LearnerOutput:
        prompt = ICRL_LEARNING_INPUT_PROMPT.format(
            attempts=buffer_as_xml,
            task=task,
            task_description=task_description,
            strategy=strategy,
        )
        return run_structured(self, prompt, LearnerOutput, self.attempts)


class CheckedRewardAgent(RewardAgent):
    def __init__(self, model: Model, attempts: int = DEFAULT_ATTEMPTS, **kwargs):
        super().__init__(model=model, **kwargs)
        self.attempts = attempts

    def generate_reward_output(self, task: str, output: str) -> RewardOutput:
        prompt = ICRL_REWARD_INPUT_PROMPT.format(task=task, output=output)
        return run_structured(self, prompt, RewardOutput, self.attempts)


class CheckedStrategistAgent(StrategistAgent):
    def __init__(self, model: Model, attempts: int = DEFAULT_ATTEMPTS, **kwargs):
        super().__init__(model=model, **kwargs)
        self.attempts = attempts

    def generate_new_strategy(
        self, task_description: str, existing_strategy: str, buffer_as_xml: str
    ) -> StrategyOutput:
        prompt = ICRL_STRATEGY_INPUT_PROMPT.format(
            task_description=task_description,
            strategy=existing_strategy,
            attempts=buffer_as_xml,
        )
        return run_structured(self, prompt, StrategyOutput, self.attempts)


class _AttemptBuffer(list):
    """Attempt buffer that drops skipped attempts (``None``), so FastICRL's
    ``auto_learn`` loop can stay as it is."""

    def extend(self, attempts) -> None:
        super().extend(a for a in attempts if a is not None)

    def append(self, attempt) -> None:
        if attempt is not None:
            super().append(attempt)


class ResilientICRLLearner(ICRLLearner):
    """``ICRLLearner`` whose structured LLM calls are checked and retried
    ``attempts`` times; a training attempt that still fails is skipped."""

    def __init__(self, *args, attempts: int = DEFAULT_ATTEMPTS, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempts = attempts
        self.buffer = _AttemptBuffer(self.buffer)
        self.skipped_attempts = 0
        self.successful_attempts = 0
        self._count_lock = threading.Lock()

        self.learner_agent = CheckedLearnerAgent(
            model=self.learner_model, attempts=attempts
        )
        if self.reward_agent is not None:
            self.reward_agent = CheckedRewardAgent(
                model=self.reward_agent.model, attempts=attempts
            )
        if self.strategist_agent is not None:
            self.strategist_agent = CheckedStrategistAgent(
                model=self.strategist_agent.model, attempts=attempts
            )

    def _generate_attempt_for_task(
        self, task: str, buffer_as_xml: str = None
    ) -> Attempt | None:
        try:
            attempt = super()._generate_attempt_for_task(
                task, buffer_as_xml=buffer_as_xml
            )
        except StructuredOutputError as error:
            with self._count_lock:
                self.skipped_attempts += 1
            logger.warning("Skipping training attempt for task %r: %s", task, error)
            return None
        with self._count_lock:
            self.successful_attempts += 1
        return attempt

    def auto_learn(self, *args, **kwargs):
        super().auto_learn(*args, **kwargs)
        if self.skipped_attempts and not self.successful_attempts:
            raise StructuredOutputError(
                f"All {self.skipped_attempts} training attempt(s) failed — "
                "the model gave no valid structured reply"
            )
        if self.skipped_attempts:
            logger.warning(
                "Training finished with %d of %d attempt(s) skipped",
                self.skipped_attempts,
                self.skipped_attempts + self.successful_attempts,
            )

    def update_strategy(self):
        try:
            super().update_strategy()
        except StructuredOutputError as error:
            logger.warning("Strategy update failed, keeping the old strategy: %s", error)
