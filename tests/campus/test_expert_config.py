from pathlib import Path

import pytest
from agno.agent import Agent

from halex.campus.models.expert_config import ExpertConfig, YAML_SUFFIX

DUMMY_EXPERTS_DIR = Path(__file__).parent.parent / "data" / "dummy_experts"
GENERAL_POEM_WRITER = DUMMY_EXPERTS_DIR / "general_poem_writer.yaml"
NATURE_POEM_WRITER = DUMMY_EXPERTS_DIR / "nature_poem_writer.yaml"


class TestFromYaml:
    def test_loads_name(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        assert config.name == "general_poem_writer"

    def test_loads_description(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        assert config.description
        assert len(config.description) > 0

    def test_loads_strategy(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        assert config.strategy

    def test_loads_strategy_history(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        assert len(config.strategies) > 1
        assert config.strategy == config.strategies[0].strategy

    def test_loads_v1_format(self, tmp_path):
        """Experts saved with FastICRL 1.x (strategy + buffer) still load."""
        path = tmp_path / "v1.yaml"
        path.write_text(
            "name: old\ntask_description: Write a poem.\nstrategy: Be vivid.\n"
            "buffer:\n- task: t\n  output: o\n  reward: 5\n"
        )
        config = ExpertConfig.from_yaml(path)
        assert config.strategy == "Be vivid."
        assert len(config.strategies) == 1

    def test_loads_task_description(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        assert config.task_description

    def test_accepts_path_object(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        assert config is not None

    def test_accepts_string_path(self):
        config = ExpertConfig.from_yaml(str(GENERAL_POEM_WRITER))
        assert config is not None

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            ExpertConfig.from_yaml("/nonexistent/path/expert.yaml")

    def test_different_experts_have_different_names(self):
        general = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        nature = ExpertConfig.from_yaml(NATURE_POEM_WRITER)
        assert general.name != nature.name


class TestToYaml:
    def test_adds_yaml_suffix_when_missing(self, tmp_path):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        out_path = str(tmp_path / "expert")
        config.to_yaml(out_path)
        assert (tmp_path / "expert.yaml").exists()

    def test_no_double_suffix_when_already_present(self, tmp_path):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        out_path = str(tmp_path / "expert.yaml")
        config.to_yaml(out_path)
        assert (tmp_path / "expert.yaml").exists()
        assert not (tmp_path / "expert.yaml.yaml").exists()

    def test_round_trip_name(self, tmp_path):
        original = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        out_path = str(tmp_path / "round_trip")
        original.to_yaml(out_path)
        reloaded = ExpertConfig.from_yaml(out_path + YAML_SUFFIX)
        assert reloaded.name == original.name

    def test_round_trip_description(self, tmp_path):
        original = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        out_path = str(tmp_path / "round_trip")
        original.to_yaml(out_path)
        reloaded = ExpertConfig.from_yaml(out_path + YAML_SUFFIX)
        assert reloaded.description == original.description

    def test_round_trip_strategy(self, tmp_path):
        original = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        out_path = str(tmp_path / "round_trip")
        original.to_yaml(out_path)
        reloaded = ExpertConfig.from_yaml(out_path + YAML_SUFFIX)
        assert reloaded.strategy == original.strategy

    def test_round_trip_strategy_history(self, tmp_path):
        original = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        out_path = str(tmp_path / "round_trip")
        original.to_yaml(out_path)
        reloaded = ExpertConfig.from_yaml(out_path + YAML_SUFFIX)
        assert reloaded.strategies == original.strategies


class TestToAgent:
    def test_returns_agent_instance(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        agent = config.to_agent()
        assert isinstance(agent, Agent)

    def test_agent_name_matches_config_name(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        agent = config.to_agent()
        assert agent.name == config.name

    def test_agent_system_message_includes_description(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        agent = config.to_agent()
        assert config.description in agent.system_message

    def test_agent_system_message_injects_strategy(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        agent = config.to_agent()
        assert config.strategy in agent.system_message

    def test_agent_system_message_injects_task_description(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        agent = config.to_agent()
        assert config.task_description in agent.system_message

    def test_agent_system_message_omits_superseded_strategies(self):
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        agent = config.to_agent()
        assert len(config.strategies) > 1  # fixture sanity check
        for entry in config.strategies[1:]:
            assert entry.strategy not in agent.system_message

    def test_agent_system_message_omits_empty_sections(self):
        """Section handling is owned by FastICRL's eval rendering: empty
        strategies/task_description must not leave empty sections."""
        config = ExpertConfig.from_yaml(GENERAL_POEM_WRITER)
        config.strategies = []
        config.task_description = ""
        agent = config.to_agent()
        assert agent.system_message.startswith(config.description)
        assert "# Learned Strategy" not in agent.system_message
        assert "# Past Attempts" not in agent.system_message

    def test_each_expert_produces_distinct_agent_name(self):
        general = ExpertConfig.from_yaml(GENERAL_POEM_WRITER).to_agent()
        nature = ExpertConfig.from_yaml(NATURE_POEM_WRITER).to_agent()
        assert general.name != nature.name
