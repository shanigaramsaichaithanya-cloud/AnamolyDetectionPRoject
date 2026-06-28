"""Structured logging with loguru — consistent format across pipeline stages."""
from __future__ import annotations

import sys
from loguru import logger


def configure_logger(level: str = "INFO", json_logs: bool = False) -> None:
    """
    Configure application logger.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        json_logs: Emit JSON lines (recommended for CloudWatch ingestion).
    """
    logger.remove()  # Remove default handler

    fmt = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | "
        "{name}:{function}:{line} | {message}"
    )

    if json_logs:
        # Loguru's serialize flag outputs NDJSON — ideal for CloudWatch Insights
        logger.add(
            sys.stdout,
            level=level,
            serialize=True,
            backtrace=True,
            diagnose=False,  # redact variable values in prod
        )
    else:
        logger.add(
            sys.stdout,
            format=fmt,
            level=level,
            colorize=True,
            backtrace=True,
            diagnose=True,
        )

    # Always write errors to file for audit trail
    logger.add(
        "logs/errors.log",
        level="ERROR",
        rotation="50 MB",
        retention="30 days",
        compression="gz",
        serialize=True,
    )


configure_logger(json_logs=False)

__all__ = ["logger", "configure_logger"]
