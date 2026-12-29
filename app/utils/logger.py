"""Structured application logging configuration."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_app_logging(logs_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure console and rotating file logging for the backend."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "backend.log"

    root_logger = logging.getLogger("app")
    root_logger.setLevel(level)

    if not root_logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger
