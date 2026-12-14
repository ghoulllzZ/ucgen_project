"""Keep the CLI pipeline's process-wide ASP dump path local to each live run."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock

from ucgen.pipeline import run_pipeline
from ucgen.types import RunArgs

from .data import PROJECT

_LOCK = Lock()


class _FallbackCounter(logging.Handler):
    count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if "fallback to MockLLM" in record.getMessage():
            self.count += 1


def run_live(root: Path, requirements: str, **settings) -> int:
    """Run in a fresh temporary workspace and disclose any provider failures."""
    req = root / "requirements.txt"
    req.write_text(requirements, encoding="utf-8")
    config = Path.cwd() / "config.yaml"
    if not config.is_file():
        config = PROJECT / "config.yaml.example"
    args = RunArgs(
        req_path=req,
        out_dir=root / "run",
        interactive=False,
        render="off",
        config_path=config if settings["backend"] != "mock" and config.is_file() else None,
        **settings,
    )
    counter = _FallbackCounter(logging.WARNING)
    logger = logging.getLogger("ucgen.pipeline")
    with _LOCK:
        previous = os.environ.get("UCGEN_ASP_DUMP_DIR")
        logger.addHandler(counter)
        try:
            run_pipeline(args)
        finally:
            logger.removeHandler(counter)
            if previous is None:
                os.environ.pop("UCGEN_ASP_DUMP_DIR", None)
            else:
                os.environ["UCGEN_ASP_DUMP_DIR"] = previous
    return counter.count
