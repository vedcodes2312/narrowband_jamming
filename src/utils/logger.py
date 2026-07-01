"""
Centralised logging factory for the BLE Narrowband Jamming simulation project.

Provides structured, configurable logging with optional log-file rotation and
a consistent format across all modules. Every module should obtain its logger
via `LoggerFactory.get_logger(__name__)` rather than calling `logging` directly.

Author: Anonymous Research Laboratory
Purpose: Decouple logging configuration from business logic across modules.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional


# Default format mirrors ISO-8601 timestamps for machine-parseable logs.
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

# Maximum log file size before rotation (10 MB).
_MAX_BYTES = 10 * 1024 * 1024

# Number of rotated backup files to retain.
_BACKUP_COUNT = 5


class LoggerFactory:
    """
    Factory for creating consistently configured module-level loggers.

    Usage (in each module):
        logger = LoggerFactory.get_logger(__name__)

    Attributes:
        _root_logger_name: Root namespace shared by all project loggers.
        _configured: Whether the root logger has been configured.
    """

    _root_logger_name: str = "ble_narrowband"
    _configured: bool = False

    @classmethod
    def configure(
        cls,
        level: str = "INFO",
        log_file: Optional[str | Path] = None,
        fmt: str = _DEFAULT_FORMAT,
        date_fmt: str = _DEFAULT_DATE_FORMAT,
        enable_rotation: bool = True,
    ) -> logging.Logger:
        """
        Configure the root project logger once for the entire application.

        Should be called once at application startup (e.g. in `main.py`).
        Subsequent calls are idempotent — the root logger is not reconfigured.

        Args:
            level: Log level string: DEBUG, INFO, WARNING, ERROR, CRITICAL.
            log_file: Optional path to the log file. Directories are created.
            fmt: Log record format string.
            date_fmt: Date/time format string for the formatter.
            enable_rotation: If True and log_file is given, use RotatingFileHandler.

        Returns:
            Configured root project logger.

        Raises:
            ValueError: If `level` is not a recognised logging level name.
        """
        numeric_level = getattr(logging, level.upper(), None)
        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid log level: '{level}'")

        root_logger = logging.getLogger(cls._root_logger_name)

        # Guard against double-configuration (e.g. repeated import in tests).
        if cls._configured:
            return root_logger

        root_logger.setLevel(numeric_level)
        formatter = logging.Formatter(fmt, datefmt=date_fmt)

        # Always attach a stdout console handler.
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # Optionally attach a file handler with rotation.
        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            if enable_rotation:
                file_handler: logging.Handler = logging.handlers.RotatingFileHandler(
                    log_path,
                    maxBytes=_MAX_BYTES,
                    backupCount=_BACKUP_COUNT,
                    encoding="utf-8",
                )
            else:
                file_handler = logging.FileHandler(log_path, encoding="utf-8")

            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

        cls._configured = True
        root_logger.debug("Root logger configured (level=%s, file=%s)", level, log_file)
        return root_logger

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Return a child logger under the project namespace.

        If the root logger has not been configured yet, a minimal
        INFO-level console-only configuration is applied automatically
        so no log records are silently lost.

        Args:
            name: Module name, typically `__name__`.

        Returns:
            Logger namespaced under the project root.
        """
        if not cls._configured:
            cls.configure()

        # Strip leading package paths so logger names stay readable.
        short_name = name.replace("src.", "")
        return logging.getLogger(f"{cls._root_logger_name}.{short_name}")

    @classmethod
    def reset(cls) -> None:
        """
        Reset the factory state (used in tests to avoid shared state).

        Removes all handlers from the root logger and clears the
        configuration flag.
        """
        root_logger = logging.getLogger(cls._root_logger_name)
        for handler in root_logger.handlers[:]:
            handler.close()
            root_logger.removeHandler(handler)
        cls._configured = False
