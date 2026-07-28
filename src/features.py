"""Offline feature extraction: 13 VCD features per decode step + Welford stats."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# ensure repo root is importable
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vcd_core.sampling_utils import extract_step_features  # noqa: E402


FEATURE_COLUMNS: list[str] = [
    "H_pos",
    "H_neg",
    "delta_H",
    "KL",
    "p_pos_max",
    "p_neg_max",
    "top1_logit_gap",
    "rank_chosen_pos",
    "rank_chosen_neg",
    "rank_gap",
    "momentum_delta_H",
    "momentum_KL",
    "rel_position",
]

METADATA_COLUMNS: list[str] = [
    "question_id",
    "step_index",
    "chosen_token_id",
    "n_steps",
    "cd_alpha",
    "cd_beta",
    "split",
]


@dataclass
class FeatureStats:
    """Per-feature mean and std computed from the training split."""
    mean: dict[str, float]
    std: dict[str, float]
    n_train_steps: int


@dataclass
class OnlineTrainStats:
    """Welford online algorithm — accumulate mean/std without storing all data."""

    _n: dict[str, int] = field(default_factory=dict)
    _mean: dict[str, float] = field(default_factory=dict)
    _M2: dict[str, float] = field(default_factory=dict)

    def update_row(self, row: dict) -> None:
        for col in FEATURE_COLUMNS:
            if col not in row:
                continue
            v = float(row[col])
            n = self._n.get(col, 0) + 1
            delta = v - self._mean.get(col, 0.0)
            mean = self._mean.get(col, 0.0) + delta / n
            delta2 = v - mean
            self._n[col] = n
            self._mean[col] = mean
            self._M2[col] = self._M2.get(col, 0.0) + delta * delta2

    @property
    def n_train_steps(self) -> int:
        return next(iter(self._n.values()), 0) if self._n else 0

    def finalize(self) -> FeatureStats:
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for col in FEATURE_COLUMNS:
            n = self._n.get(col, 0)
            means[col] = self._mean.get(col, 0.0)
            if n > 1:
                variance = self._M2.get(col, 0.0) / n
                stds[col] = math.sqrt(max(variance, 0.0))
            else:
                stds[col] = 1.0
        return FeatureStats(mean=means, std=stds, n_train_steps=self.n_train_steps)


def _qid_to_split(qid: int, seed: int) -> str:
    h = int(hashlib.md5(f"{qid}:{seed}".encode()).hexdigest(), 16)
    p = h % 100
    if p < 80:
        return "train"
    elif p < 90:
        return "val"
    return "test"


def iter_sample_feature_rows(
    qid: int,
    steps: list[dict],
    *,
    split_seed: int = 42,
) -> Iterator[dict]:
    """Yield one feature dict per decode step for a single JSONL sample.

    Each yielded dict contains METADATA_COLUMNS + FEATURE_COLUMNS (raw values).
    Z-scored columns are NOT included — call zscore_row() separately.
    """
    split = _qid_to_split(qid, split_seed)
    n_steps = len(steps)
    prior_delta_h: list[float] = []
    prior_kl: list[float] = []

    for step_idx, step in enumerate(steps):
        feats = extract_step_features(
            step,
            step_index=step_idx,
            n_steps=n_steps,
            prior_delta_h=prior_delta_h,
            prior_kl=prior_kl,
        )
        prior_delta_h.append(feats["delta_H"])
        prior_kl.append(feats["KL"])

        row: dict = {
            "question_id": int(qid),
            "step_index": int(step_idx),
            "chosen_token_id": int(step.get("chosen_token_id", -1)),
            "n_steps": int(n_steps),
            "cd_alpha": float(step.get("cd_alpha", 0.5)),
            "cd_beta": float(step.get("cd_beta", 0.1)),
            "split": split,
        }
        row.update(feats)
        yield row


def zscore_row(row: dict, stats: FeatureStats) -> dict:
    """Return {col_z: z-scored value} for all 13 feature columns."""
    out: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        v = float(row[col])
        m = stats.mean.get(col, 0.0)
        s = stats.std.get(col, 1.0) or 1.0
        out[f"{col}_z"] = (v - m) / s
    return out


def save_feature_stats(stats: FeatureStats, path: Path) -> None:
    """Save FeatureStats as JSON (compatible with vcd_core.sampling_utils.zscore_row)."""
    data = {
        "mean": stats.mean,
        "std": stats.std,
        "n_train_steps": stats.n_train_steps,
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_feature_stats(path: Path) -> FeatureStats:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return FeatureStats(
        mean=data["mean"],
        std=data["std"],
        n_train_steps=int(data.get("n_train_steps", 0)),
    )
