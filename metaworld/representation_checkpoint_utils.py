#!/usr/bin/env python3
"""Utilities for selecting trained checkpoints for representation probes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Optional, Tuple


def cfg_get(cfg: Dict, key: str, default=None):
    return cfg.get(key, default) if isinstance(cfg, dict) else default


def uses_state_append(cfg: Dict) -> bool:
    """Return the effective state-append/state-projection setting saved in config."""
    use_state_proj = bool(cfg_get(cfg, "use_state_proj", True))
    if "no_state_proj" in cfg:
        use_state_proj = not bool(cfg_get(cfg, "no_state_proj"))
    return use_state_proj


def _last_numeric_training_step(run_dir: Path) -> float:
    """Best-effort final training step used only to break ties between reruns."""
    metrics = run_dir / "metrics.csv"
    if not metrics.exists():
        return -1.0
    preferred = (
        "total_env_steps",
        "total_steps",
        "env_steps",
        "timesteps",
        "timestep",
        "step",
    )
    try:
        with metrics.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return -1.0
    if not rows:
        return -1.0
    for key in preferred:
        vals = []
        for row in rows:
            try:
                vals.append(float(row.get(key, "")))
            except (TypeError, ValueError):
                pass
        if vals:
            return max(vals)
    return float(len(rows))


def discover_ml10_state_appended_run(
    results_root: str | Path = "results/03_state_projection/ML10",
    checkpoint_seed: int = 1,
) -> Tuple[Path, Dict]:
    """Find a finished ML10 checkpoint whose saved config has state append enabled.

    Folder names are deliberately *not* trusted.  This matters for older result trees
    where ``state_proj`` / ``no_state_proj`` labels were swapped.  Selection is based
    on ``config.json`` and requires ``use_state_proj=True`` (effective setting).
    """
    root = Path(results_root)
    if not root.exists():
        raise FileNotFoundError(f"ML10 results root does not exist: {root}")

    candidates = []
    for config_path in root.rglob("config.json"):
        run_dir = config_path.parent
        checkpoint = run_dir / "ttt_ecet_policy.pth"
        if not checkpoint.exists():
            continue
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(cfg_get(cfg, "task_set", "")) != "ML10":
            continue
        if not uses_state_append(cfg):
            continue
        try:
            seed = int(cfg_get(cfg, "seed"))
        except (TypeError, ValueError):
            continue
        if seed != int(checkpoint_seed):
            continue

        # Prefer the run that reached the furthest training step, then the newest
        # checkpoint.  This makes "final checkpoint" deterministic when reruns exist.
        score = (
            _last_numeric_training_step(run_dir),
            checkpoint.stat().st_mtime_ns,
        )
        candidates.append((score, run_dir, cfg))

    if not candidates:
        raise FileNotFoundError(
            "Could not find an ML10 checkpoint with state appended for "
            f"seed={checkpoint_seed} under {root}. Expected config.json with "
            "task_set='ML10', effective use_state_proj=True, and ttt_ecet_policy.pth."
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, run_dir, cfg = candidates[0]
    return run_dir, cfg


def default_tsne_dir_for_run(run_dir: str | Path) -> Path:
    return Path(run_dir) / "tsne_state_appended"
