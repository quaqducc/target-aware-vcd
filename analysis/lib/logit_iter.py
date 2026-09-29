"""Iterate over VCD step-logit JSONL files, yielding one sample at a time."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterator


def iter_logit_samples(logit_path: Path) -> Iterator[tuple[int, list[dict]]]:
    """Yield (question_id, steps) for each sample in a VCD step-logit JSONL.

    JSONL format (two interleaved record types):
      {"sample_start": true, "question_id": <int>}          ← sample header
      {"step": <int>, "chosen_token_id": <int>,              ← step record
       "pos_topk": {"token_ids": [...], "logits": [...]},
       "neg_topk": {"token_ids": [...], "logits": [...]},
       "chosen_token_str": "...", "cd_alpha": ..., ...}
    """
    current_qid: int | None = None
    current_steps: list[dict] = []

    with open(logit_path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if obj.get("sample_start"):
                if current_qid is not None and current_steps:
                    yield current_qid, current_steps
                current_qid = int(obj["question_id"])
                current_steps = []
            else:
                current_steps.append(obj)

    if current_qid is not None and current_steps:
        yield current_qid, current_steps


def iter_logit_samples_flat(logit_path: Path) -> Iterator[tuple[int, list[dict]]]:
    """Yield (question_id, steps) from a flat JSONL without 'sample_start' markers.

    For logit files where sample boundaries are records containing 'question_id'
    but NOT 'step' or 'chosen_token_id' (e.g. {"question_id": 9}).
    """
    current_qid: int | None = None
    current_steps: list[dict] = []

    with open(logit_path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if "question_id" in obj and "step" not in obj and "chosen_token_id" not in obj:
                if current_qid is not None and current_steps:
                    yield current_qid, current_steps
                current_qid = int(obj["question_id"])
                current_steps = []
            else:
                current_steps.append(obj)

    if current_qid is not None and current_steps:
        yield current_qid, current_steps


def _iter_lines_from_zip(zip_path: Path) -> Iterator[str]:
    """Yield decoded lines from the logit JSONL inside a Kaggle-output zip."""
    with zipfile.ZipFile(zip_path) as z:
        logit_name = next(
            i.filename for i in z.infolist()
            if "part" in i.filename and i.filename.endswith(".jsonl")
            and "answers" not in i.filename
        )
        with z.open(logit_name) as fh:
            for raw in fh:
                line = raw.decode("utf-8").strip()
                if line:
                    yield line


def iter_logit_samples_from_zips(
    zip_paths: list[Path],
) -> Iterator[tuple[int, list[dict]]]:
    """Yield (question_id, steps) streaming directly from multiple zip files.

    Zips are read in the order given; no extraction to disk required.
    Each zip must contain exactly one logit JSONL (filename contains 'part',
    ends with '.jsonl', and does not contain 'answers').
    """
    current_qid: int | None = None
    current_steps: list[dict] = []

    for zip_path in zip_paths:
        for line in _iter_lines_from_zip(zip_path):
            obj = json.loads(line)
            if obj.get("sample_start"):
                if current_qid is not None and current_steps:
                    yield current_qid, current_steps
                current_qid = int(obj["question_id"])
                current_steps = []
            else:
                current_steps.append(obj)

    if current_qid is not None and current_steps:
        yield current_qid, current_steps
