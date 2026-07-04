"""
Structured logging setup. Call configure_logging() once at process startup
(API startup, job entrypoint, script main). Everything downstream just uses
logging.getLogger(__name__) as normal.

Uses plain text formatting for development (readable in a terminal) and a
single-line key=value format for production (greppable, and close enough to
structured that most log shippers can parse it without extra config).
"""
import logging
import sys


class KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = (
            f'ts="{self.formatTime(record)}" '
            f'level={record.levelname} '
            f'logger={record.name} '
            f'msg="{record.getMessage()}"'
        )
        if record.exc_info:
            base += f" exc_info={self.formatException(record.exc_info)!r}"
        return base


def configure_logging(level: str = "INFO", environment: str = "development") -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())

    # Avoid duplicate handlers if this gets called more than once (e.g. in tests)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if environment == "production":
        handler.setFormatter(KeyValueFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
    root.addHandler(handler)

    # Quiet down noisy third-party loggers unless we're debugging
    if level.upper() != "DEBUG":
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
