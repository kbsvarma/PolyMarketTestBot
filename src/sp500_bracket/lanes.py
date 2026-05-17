"""Multi-lane orchestrator — runs S&P and Nasdaq runners concurrently.

Each lane is fully independent: its own feed, signal evaluator, executor,
log files, daily summary. The orchestrator just spawns one asyncio task
per lane and waits for them.
"""
from __future__ import annotations

import asyncio
from typing import Sequence

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config
from src.sp500_bracket.runner import SPBracketRunner


def build_default_lanes() -> list[SPBracketConfig]:
    """Default: SP500 + NDX, both paper mode."""
    return [SPBracketConfig(), make_nasdaq_config()]


class MultiLaneOrchestrator:
    def __init__(self, configs: Sequence[SPBracketConfig] | None = None):
        configs = configs or build_default_lanes()
        self.runners = [SPBracketRunner(c) for c in configs]

    async def run(self) -> None:
        tasks = [asyncio.create_task(r.run(), name=f"runner:{r.cfg.lane}") for r in self.runners]
        logger.info(f"[orchestrator] launched {len(tasks)} lanes: " + ", ".join(r.cfg.lane for r in self.runners))
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            raise

    async def close(self) -> None:
        for r in self.runners:
            await r.close()
