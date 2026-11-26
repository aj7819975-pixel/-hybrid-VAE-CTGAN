"""Centralised logging configuration for the Hybrid VAE-CTGAN project.

All modules should obtain their logger via :func:`get_logger` rather than
calling ``print()`` or configuring ``logging`` directly.  This ensures a
consistent format and makes it easy to redirect output (e.g. to a file or a
structured logging backend) in one place.

Example usage::

    from src.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Training started with %d rows.", len(df))
"""

from __future__ import annotations

import logging
import sys

# ---------------------------------------------------------------------------
# Module-level flag so the root handler is added exactly once even if
# get_logger() is called from multiple modules at import time.
# ---------------------------------------------------------------------------
_configured: bool = False

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s — %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with a human-readable stream handler.

    This is called automatically the first time :func:`get_logger` is used.
    Call it explicitly at application startup (e.g. in ``app.py`` or
    ``train.py``) to set a custom *level*.

    Args:
        level: The minimum severity level to emit.  Defaults to ``INFO``.
    """
    global _configured  # noqa: PLW0603
    if _configured:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid adding duplicate handlers if a framework (e.g. Flask) already
    # attached one before our first import.
    if not root.handlers:
        root.addHandler(handler)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger, ensuring the root handler is initialised.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A :class:`logging.Logger` instance ready to use.
    """
    configure_logging()
    return logging.getLogger(name)
