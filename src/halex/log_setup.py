import faulthandler
import logging
import signal
import sys
import threading
import time
import traceback

from halex.debug_trace import PACKAGE_LOGGER_NAME, install_llm_request_logging

# Attribute set on handlers created here so re-enabling replaces them
# instead of stacking duplicates.
_HANDLER_MARKER = "_halex_verbose_handler"
_WATCHDOG_MARKER = "_halex_stall_watchdog"

# The thread name matters: experts train and tasks run in thread pools, and a
# hang shows up as a thread whose last line is an "enter" with no "exit".
_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)8s] [%(threadName)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

DEFAULT_STALL_DUMP_S = 120.0


class _StallWatchdog(logging.Handler):
    """Remembers when the last record was logged. If nothing is logged for
    ``stall_s`` seconds, logs the stack of every thread once (then again
    only after new activity and another quiet period)."""

    def __init__(self, logger: logging.Logger, stall_s: float):
        super().__init__(level=logging.DEBUG)
        self._logger = logger
        self._stall_s = stall_s
        self._last = time.monotonic()
        self._dumped = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._watch, name="halex-stall-watchdog", daemon=True
        )
        self._thread.start()

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == self._logger.name + ".watchdog":
            return
        self._last = time.monotonic()
        self._dumped = False

    def _watch(self) -> None:
        while not self._stop.wait(min(self._stall_s / 4, 5.0)):
            idle = time.monotonic() - self._last
            if idle >= self._stall_s and not self._dumped:
                self._dumped = True
                self._dump(idle)

    def _dump(self, idle: float) -> None:
        names = {t.ident: t.name for t in threading.enumerate()}
        stacks = []
        for ident, frame in sys._current_frames().items():
            if ident == threading.get_ident():
                continue
            stack = "".join(traceback.format_stack(frame))
            stacks.append(f"--- Thread {names.get(ident, ident)} ---\n{stack}")
        logging.getLogger(self._logger.name + ".watchdog").warning(
            "No log activity for %.0fs — possible deadlock. Stacks of all threads:\n%s",
            idle,
            "\n".join(stacks),
        )

    def close(self) -> None:
        self._stop.set()
        super().close()


def enable_verbose_logging(
    log_file: str | None = "halex.log",
    stall_dump_s: float | None = DEFAULT_STALL_DUMP_S,
) -> logging.Logger:
    """Log every pipeline step of the `halex` package to the console and,
    unless `log_file` is None, to a file.

    At this (DEBUG) level you also get:
    - every HALEX method call (enter / exit with duration / exception) on
      ``halex.trace``,
    - every LLM request with all its messages, and the response, on
      ``halex.llm``,
    - every decision-model request and response on ``halex.decision.client``,
    - a dump of all thread stacks when nothing is logged for ``stall_dump_s``
      seconds (None disables it). ``kill -USR1 <pid>`` dumps them to stderr
      at any time.

    Console output goes to stderr. Safe to call repeatedly: previously
    attached verbose handlers are replaced, not duplicated.
    """
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)

    for handler in [
        h
        for h in logger.handlers
        if getattr(h, _HANDLER_MARKER, False) or getattr(h, _WATCHDOG_MARKER, False)
    ]:
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    setattr(console_handler, _HANDLER_MARKER, True)
    logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARKER, True)
        logger.addHandler(file_handler)

    if stall_dump_s:
        watchdog = _StallWatchdog(logger, stall_dump_s)
        setattr(watchdog, _WATCHDOG_MARKER, True)
        logger.addHandler(watchdog)

    install_llm_request_logging()

    if hasattr(signal, "SIGUSR1") and threading.current_thread() is threading.main_thread():
        try:
            faulthandler.register(signal.SIGUSR1, all_threads=True)
        except (ValueError, RuntimeError, OSError):
            pass  # e.g. stderr has no file descriptor (some notebook setups)

    return logger
