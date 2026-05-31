"""CSV logger for evaluation runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping


class ExperimentLogger:
    def __init__(self, filename, run_name, output_dir="data"):
        self.run_name = run_name
        self.filepath = Path(output_dir) / filename

        self.headers = [
            "run_name",
            "episode",
            "human_reward",
            "yautja_reward",
            "survival_steps",
            "extraction_count",
            "human_deaths",
            "alliance_steps",
        ]

        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self.filepath.exists() or self.filepath.stat().st_size == 0:
            with self.filepath.open(mode="w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.headers)
                writer.writeheader()

    def log_episode(self, episode_idx: int, metrics: Mapping[str, Any]):
        """Append one evaluation episode to the CSV file.

        Missing metrics default to 0 so callers can record only the values they
        actually track in a given evaluation loop.
        """
        row = {
            "run_name": self.run_name,
            "episode": episode_idx,
            "human_reward": round(float(metrics.get("human_reward", 0.0)), 2),
            "yautja_reward": round(float(metrics.get("yautja_reward", 0.0)), 2),
            "survival_steps": int(metrics.get("survival_steps", 0)),
            "extraction_count": int(metrics.get("extraction_count", 0)),
            "human_deaths": int(metrics.get("human_deaths", 0)),
            "alliance_steps": int(metrics.get("alliance_steps", 0)),
        }

        with self.filepath.open(mode="a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.headers)
            writer.writerow(row)