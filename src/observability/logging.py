"""Structured logging configuration with Loki integration.

Configures loguru to output JSON-formatted logs and optionally
push them to Grafana Loki for centralized log aggregation.

Usage::

    from src.observability.logging import setup_logging

    setup_logging()  # call once at startup
"""

from __future__ import annotations

import sys
import json
from datetime import datetime, timezone

from loguru import logger


def _json_sink(message: object) -> None:
    """Loguru sink that outputs structured JSON to stderr."""
    record = message.record
    log_entry = {
        "timestamp": record["time"].strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "level": record["level"].name,
        "message": record["message"],
        "module": record["module"],
        "function": record["function"],
        "line": record["line"],
    }
    if record["extra"]:
        log_entry["extra"] = {
            k: str(v) for k, v in record["extra"].items()
            if k not in ("_loki",)
        }
    sys.stderr.write(json.dumps(log_entry) + "\n")


def setup_logging(
    *,
    level: str = "INFO",
    json_output: bool = False,
    loki_url: str | None = None,
) -> None:
    """Configure application logging.

    Args:
        level:       Log level (DEBUG, INFO, WARNING, ERROR).
        json_output: If True, output structured JSON logs (for production).
        loki_url:    If set, push logs to Loki (e.g. "http://localhost:3100").
    """
    logger.remove()

    if json_output:
        logger.add(_json_sink, level=level, serialize=False)
    else:
        logger.add(
            sys.stderr,
            level=level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
                   "<level>{message}</level>",
        )

    if loki_url:
        try:
            import logging_loki

            loki_handler = logging_loki.LokiHandler(
                url=f"{loki_url}/loki/api/v1/push",
                tags={"app": "clinical-trials-rag"},
                version="1",
            )
            import logging

            logging.getLogger("loki").addHandler(loki_handler)
            logger.add(
                loki_handler,
                level=level,
                format="{message}",
            )
            logger.info("Loki logging enabled: {url}", url=loki_url)
        except ImportError:
            logger.warning(
                "logging_loki not installed. Run: pip install python-logging-loki"
            )
        except Exception as e:
            logger.warning("Failed to connect to Loki: {err}", err=str(e))

    logger.info("Logging configured: level={level}, json={json}", level=level, json=json_output)
