from pathlib import Path
from unittest.mock import patch

import pytest

from halex.campus.core import Campus
from halex.campus.models.expert_config import ExpertConfig
from halex.campus.models.training_task_list import TrainingTask, TrainingTaskList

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


class TestCampusInstantiation:
    def test_global_task_stored(self, campus):
        assert campus.global_task == "Write poems."

    def test_expert_save_dir_stored(self, campus):
        assert campus.expert_save_dir == DUMMY_EXPERTS_DIR

    def test_auto_save_default_true(self, campus):
        assert campus.auto_save is True

    def test_in_memory_experts_default_empty(self, campus):
        assert campus.in_memory_experts == []

    def test_auto_save_can_be_disabled(self, mock_model):
        campus = Campus(
            global_task="task",
            expert_save_dir=DUMMY_EXPERTS_DIR,
            auto_save=False,
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_generator_model=mock_model,
        )
        assert campus.auto_save is False


class TestGetExperts:
    def test_returns_list(self, campus):
        experts = campus.get_experts()
        assert isinstance(experts, list)

    def test_returns_expert_config_instances(self, campus):
        experts = campus.get_experts()
        assert all(isinstance(e, ExpertConfig) for e in experts)

    def test_finds_multiple_experts(self, campus):
        experts = campus.get_experts()
        assert len(experts) > 1

    def test_expert_names_not_empty(self, campus):
        experts = campus.get_experts()
        assert all(e.name for e in experts)

    def test_expert_descriptions_are_strings(self, campus):
        experts = campus.get_experts()
        assert all(isinstance(e.description, str) for e in experts)

    def test_empty_directory_returns_empty_list(self, mock_model, tmp_path):
        campus = Campus(
            global_task="task",
            expert_save_dir=str(tmp_path),
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_generator_model=mock_model,
        )
        assert campus.get_experts() == []

    def test_invalid_yaml_is_skipped_gracefully(self, mock_model, tmp_path):
        # Valid YAML but missing required ExpertConfig fields — should be skipped with a warning
        (tmp_path / "incomplete.yaml").write_text("some_key: some_value\n")
        campus = Campus(
            global_task="task",
            expert_save_dir=str(tmp_path),
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_generator_model=mock_model,
        )
        assert campus.get_experts() == []

    def test_only_yaml_files_are_loaded(self, mock_model, tmp_path):
        # Non-yaml files should be ignored
        (tmp_path / "not_an_expert.txt").write_text("not yaml")
        campus = Campus(
            global_task="task",
            expert_save_dir=str(tmp_path),
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_generator_model=mock_model,
        )
        assert campus.get_experts() == []


class TestCampusSkipsExistingExperts:
    """Retraining an existing expert wastes tokens and overwrites its learned
    state — the Campus must skip training when the (normalized) name exists.
    LLM callers demonstrably re-request identical names, so this is enforced
    in code, not in prompts."""

    def test_has_expert_finds_saved_expert(self, campus):
        assert campus.has_expert("general_poem_writer") is True

    def test_has_expert_misses_unknown_name(self, campus):
        assert campus.has_expert("nonexistent_expert") is False

    def test_has_expert_finds_in_memory_expert(self, campus):
        campus.in_memory_experts.append(
            ExpertConfig(
                name="memory_only_expert",
                description="d",
                task_description="t",
            )
        )
        assert campus.has_expert("memory_only_expert") is True

    def test_existing_expert_is_not_retrained(self, campus):
        with (
            patch("halex.campus.core.Agent") as MockAgent,
            patch("halex.campus.core.ResilientICRLLearner") as MockLearner,
        ):
            # "General Poem Writer" normalizes to the existing id.
            result = campus.train_new_expert(
                expert_name="General Poem Writer",
                expert_task="Write poems.",
                description="d",
            )

        assert result == "general_poem_writer"
        MockAgent.assert_not_called()
        MockLearner.assert_not_called()


class TestCampusReusesNamedExpert:
    """LLM callers demonstrably train rebranded variants of existing experts
    despite prompt rules. The rule is therefore simple and hard: if the caller
    names an existing expert as able to cover the task, that expert is reused
    — training requires an explicit 'none'."""

    def _make_training_campus(self, mock_model, tmp_path) -> Campus:
        ExpertConfig(
            name="nature_poem_writer", description="d", task_description="t"
        ).to_yaml(str(tmp_path / "nature_poem_writer"))
        return Campus(
            global_task="Write poems.",
            expert_save_dir=str(tmp_path),
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_generator_model=mock_model,
        )

    def _train(self, campus, expert_name, closest):
        task_list = TrainingTaskList(
            tasks=[TrainingTask(task="Write a poem.", relevance_justification="r")]
        )
        with (
            patch("halex.campus.core.Agent") as MockAgent,
            patch("halex.campus.core.ResilientICRLLearner") as MockLearner,
        ):
            MockAgent.return_value.run.return_value.content = task_list
            MockLearner.return_value.agent_save_state.model_dump.return_value = {
                "task_description": "t",
                "strategy": "s",
                "buffer": [],
            }
            return campus.train_new_expert(
                expert_name=expert_name,
                expert_task="Write poems.",
                description="d",
                closest_existing_expert=closest,
            )

    def test_named_existing_expert_is_reused(self, mock_model, tmp_path):
        campus = self._make_training_campus(mock_model, tmp_path)

        result = self._train(
            campus, "nature_poem_specialist", closest="nature_poem_writer"
        )

        assert result == "nature_poem_writer"
        assert not (tmp_path / "nature_poem_specialist.yaml").exists()

    def test_none_triggers_training(self, mock_model, tmp_path):
        campus = self._make_training_campus(mock_model, tmp_path)

        result = self._train(campus, "cyberpunk_poem_writer", closest="none")

        assert result == "cyberpunk_poem_writer"
        assert (tmp_path / "cyberpunk_poem_writer.yaml").is_file()

    def test_nonexistent_closest_falls_through_to_training(
        self, mock_model, tmp_path
    ):
        """A hallucinated expert id must not block training."""
        campus = self._make_training_campus(mock_model, tmp_path)

        result = self._train(
            campus, "cyberpunk_poem_writer", closest="made_up_expert"
        )

        assert result == "cyberpunk_poem_writer"
        assert (tmp_path / "cyberpunk_poem_writer.yaml").is_file()




class TestCampusParallelTraining:
    """train_new_experts trains missing experts concurrently instead of one
    after another, which dominated the first-run latency."""

    @staticmethod
    def _requests(*names):
        from halex.campus.core import ExpertTrainingRequest

        return [
            ExpertTrainingRequest(expert_name=n, expert_task="t", description="d")
            for n in names
        ]

    def test_trainings_run_concurrently(self, campus):
        import threading

        # Every training waits until all three are running at once; trained
        # sequentially, the barrier would time out.
        barrier = threading.Barrier(3, timeout=5)

        def fake_train(self, expert_name, **kwargs):
            barrier.wait()
            return expert_name

        with patch.object(Campus, "train_new_expert", fake_train):
            names = campus.train_new_experts(self._requests("a", "b", "c"))

        assert names == ["a", "b", "c"]

    def test_max_parallel_training_caps_concurrency(self, mock_model, tmp_path):
        import threading
        import time

        campus = Campus(
            global_task="Write poems.",
            expert_save_dir=str(tmp_path),
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_generator_model=mock_model,
            max_parallel_training=2,
        )
        lock, running, peak = threading.Lock(), [0], [0]

        def fake_train(self, expert_name, **kwargs):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.05)
            with lock:
                running[0] -= 1
            return expert_name

        with patch.object(Campus, "train_new_expert", fake_train):
            campus.train_new_experts(self._requests("a", "b", "c", "d"))

        assert peak[0] == 2

    def test_duplicate_names_are_trained_once(self, campus):
        with patch.object(Campus, "train_new_expert", return_value="x") as train:
            names = campus.train_new_experts(self._requests("X", "x"))

        train.assert_called_once()
        assert names == ["x", "x"]

    def test_empty_request_list(self, campus):
        assert campus.train_new_experts([]) == []

    def test_failure_raises_after_other_trainings_finish(self, campus):
        import time

        finished = []

        def fake_train(self, expert_name, **kwargs):
            if expert_name == "bad":
                raise RuntimeError("boom")
            time.sleep(0.05)
            finished.append(expert_name)
            return expert_name

        with patch.object(Campus, "train_new_expert", fake_train):
            with pytest.raises(RuntimeError, match="boom"):
                campus.train_new_experts(self._requests("bad", "good"))

        assert finished == ["good"]
