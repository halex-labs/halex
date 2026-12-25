import logging

import pytest

from halex.log_setup import PACKAGE_LOGGER_NAME, enable_verbose_logging


@pytest.fixture(autouse=True)
def restore_halex_logger():
    """Undo any handler/level changes a test makes to the package logger."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    old_level = logger.level
    old_handlers = list(logger.handlers)
    yield
    for handler in list(logger.handlers):
        if handler not in old_handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(old_level)


def _verbose_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if getattr(h, "_halex_verbose_handler", False)]


def test_attaches_console_and_file_handlers(tmp_path):
    logger = enable_verbose_logging(str(tmp_path / "run.log"))

    file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    console_handlers = [
        h
        for h in logger.handlers
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    ]

    assert file_handlers
    assert console_handlers
    assert logger.level == logging.DEBUG


def test_console_only_when_log_file_none():
    logger = enable_verbose_logging(None)

    assert not [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    assert _verbose_handlers(logger)


def test_reenabling_does_not_duplicate_handlers(tmp_path):
    enable_verbose_logging(str(tmp_path / "run.log"))
    logger = enable_verbose_logging(str(tmp_path / "run.log"))

    assert len(_verbose_handlers(logger)) == 2  # one console + one file


def test_step_messages_reach_log_file(tmp_path):
    log_file = tmp_path / "run.log"
    logger = enable_verbose_logging(str(log_file))

    # Component modules log via child loggers that propagate to "halex".
    logging.getLogger("halex.runtime.core").debug("Task [T1] output:\nhello")

    for handler in logger.handlers:
        handler.flush()
    assert "Task [T1] output" in log_file.read_text(encoding="utf-8")


def test_halex_constructor_enables_verbose(tmp_path, mock_model):
    from halex import HALEX

    log_file = tmp_path / "pipeline.log"
    HALEX(
        model=mock_model,
        global_task="Testing.",
        expert_save_dir=str(tmp_path),
        verbose=True,
        log_file=str(log_file),
    )

    assert log_file.exists()
    assert len(_verbose_handlers(logging.getLogger(PACKAGE_LOGGER_NAME))) == 2


def test_halex_constructor_defaults_to_quiet(tmp_path, mock_model):
    from halex import HALEX

    HALEX(
        model=mock_model,
        global_task="Testing.",
        expert_save_dir=str(tmp_path),
    )

    assert not _verbose_handlers(logging.getLogger(PACKAGE_LOGGER_NAME))


def test_trace_methods_logs_enter_exit_and_errors(caplog):
    from halex.debug_trace import trace_methods

    @trace_methods
    class Worker:
        def add(self, a, b):
            return a + b

        def fail(self):
            raise ValueError("boom")

    logging.getLogger(PACKAGE_LOGGER_NAME).setLevel(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger="halex.trace"):
        assert Worker().add(1, b=2) == 3
        with pytest.raises(ValueError):
            Worker().fail()

    text = caplog.text
    assert "→" in text and "Worker.add(1, b=2)" in text
    assert "← " in text and "-> 3" in text
    assert "Worker.fail raised ValueError: boom" in text


def test_trace_is_silent_without_debug(caplog):
    from halex.debug_trace import traced

    @traced
    def f():
        return 1

    logging.getLogger(PACKAGE_LOGGER_NAME).setLevel(logging.INFO)
    with caplog.at_level(logging.INFO, logger="halex"):
        assert f() == 1
    assert "halex.trace" not in caplog.text


def test_llm_requests_and_responses_are_logged(caplog, mock_model, monkeypatch):
    from agno.agent import Agent
    from agno.models.response import ModelResponse

    from halex.debug_trace import install_llm_request_logging

    install_llm_request_logging()
    monkeypatch.setattr(
        type(mock_model),
        "invoke",
        lambda self, **kw: ModelResponse(role="assistant", content="the answer"),
    )

    logging.getLogger(PACKAGE_LOGGER_NAME).setLevel(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger="halex.llm"):
        Agent(model=mock_model, system_message="be brief").run("the question")

    text = caplog.text
    assert "LLM request" in text
    assert "be brief" in text and "the question" in text
    assert "the answer" in text


def test_stall_watchdog_dumps_thread_stacks(tmp_path):
    import time

    log_file = tmp_path / "run.log"
    logger = enable_verbose_logging(str(log_file), stall_dump_s=0.2)
    logging.getLogger("halex.x").info("start")
    time.sleep(0.6)

    for handler in logger.handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "possible deadlock" in text
    assert "--- Thread MainThread ---" in text
