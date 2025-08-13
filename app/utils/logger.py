from __future__ import annotations
from loguru import logger
from pathlib import Path
import sys
from .. import config

_configured = False

def setup_logger(name: str = "app") -> None:
    global _configured
    if _configured:
        return

    # Remove default sink
    logger.remove()

    level = config._str("LOG_LEVEL", "INFO")
    rotation = config._str("LOG_ROTATION", "5 MB")
    retention = config._str("LOG_RETENTION", "7 days")

    # Console sink
    logger.add(sys.stderr, level=level, enqueue=True, backtrace=False, diagnose=False)

    # File sink per run
    run_log = Path(config.RUN_DIR) / f"{name}.log"
    run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.add(run_log, level=level, rotation=rotation, retention=retention, enqueue=True)

    _configured = True

__all__ = ["logger", "setup_logger"]
