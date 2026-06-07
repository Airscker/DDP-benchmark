from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole = int(round(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def setup_logger(log_path: Path, logger_name: str) -> logging.Logger:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, payload: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


class ProgressReporter:
    def __init__(
        self,
        total_steps: int,
        label: str,
        logger: logging.Logger,
        interval_seconds: float = 10.0,
        bar_width: int = 24,
    ):
        self.total_steps = max(1, int(total_steps))
        self.label = label
        self.logger = logger
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.bar_width = bar_width
        self.start_time = time.time()
        self.last_report_time = self.start_time

    def update(self, completed_steps: int, metrics: Optional[Dict[str, float]] = None, force: bool = False) -> None:
        now = time.time()
        if not force and self.interval_seconds > 0.0 and now - self.last_report_time < self.interval_seconds:
            return

        completed = min(max(int(completed_steps), 0), self.total_steps)
        fraction = completed / self.total_steps
        filled = int(round(fraction * self.bar_width))
        bar = "#" * filled + "-" * (self.bar_width - filled)
        elapsed = now - self.start_time
        rate = completed / elapsed if elapsed > 0.0 else 0.0
        remaining = (self.total_steps - completed) / rate if rate > 0.0 else float("inf")
        metric_text = ""
        if metrics:
            metric_text = " | " + " ".join(f"{key}={value:.4e}" for key, value in metrics.items())
        self.logger.info(
            "%s [%s] %d/%d (%.1f%%) elapsed=%s eta=%s%s",
            self.label,
            bar,
            completed,
            self.total_steps,
            100.0 * fraction,
            _format_seconds(elapsed),
            _format_seconds(remaining) if remaining != float("inf") else "--:--",
            metric_text,
        )
        self.last_report_time = now

    def close(self, metrics: Optional[Dict[str, float]] = None) -> None:
        self.update(self.total_steps, metrics=metrics, force=True)
