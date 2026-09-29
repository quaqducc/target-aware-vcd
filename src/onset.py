"""Object-onset labeling: classify each decode step as object_onset / non_object.

Uses the CHAIR evaluator (eval_chair.CHAIR) which does NLTK lemmatization + MSCOCO
word matching.  Detection is done by calling caption_to_words() incrementally on the
reconstructed text so that context-sensitive lemmatization is honoured.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

# CHAIR is imported lazily inside load_chair_evaluator to avoid NLTK/COCO overhead
# when only onset utility functions (labels_to_rows, resolve_coco_path) are needed.

_COCO_PATH: Path | None = None


def resolve_coco_path(coco_path=None) -> Path | None:
    """Set (or return) the global COCO annotation directory.

    Call once with a path before load_chair_evaluator; subsequent calls without
    an argument return the cached value.
    """
    global _COCO_PATH
    if coco_path is not None:
        _COCO_PATH = Path(coco_path)
    return _COCO_PATH


def _default_coco_path() -> Path:
    return _ROOT / "eval_instances"


def load_chair_evaluator(
    coco_path=None,
    cache_path=None,
    *,
    rebuild_cache: bool = False,
):
    """Return an initialised CHAIR evaluator (with imid_to_objects populated).

    Args:
        coco_path:      path to eval_instances/ (or folder with captions_*.json +
                        instances_*.json).  Falls back to global set by
                        resolve_coco_path() then to eval_instances/.
        cache_path:     if given and exists, deserialise from pickle to skip the
                        expensive COCO load; write pickle after first build.
        rebuild_cache:  ignore existing cache and rebuild.
    """
    if cache_path is not None and Path(cache_path).is_file() and not rebuild_cache:
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    from eval_chair import CHAIR  # type: ignore  # loaded via sys.path

    effective_path = (
        Path(coco_path) if coco_path is not None
        else (_COCO_PATH or _default_coco_path())
    )
    evaluator = CHAIR(str(effective_path))

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(evaluator, fh)

    return evaluator


def label_steps_for_caption(
    caption: str,
    step_strs: list[str],
    chair,
    question_id: int | None = None,
) -> list[dict]:
    """Classify each decoding step as object_onset or non_object.

    Algorithm (O(1) CHAIR calls):
      1. Call chair.caption_to_words() ONCE on the full caption to get all
         canonical COCO words present anywhere in the caption.
      2. Walk token-by-token, tracking the first step where each canonical
         word appears as a lowercase substring in the accumulated text.
      3. That step is marked object_onset; all others are non_object.

    This replaces the O(N) per-sample CHAIR call loop, which is extremely slow
    for models (e.g. BLIP-2) that repeat the caption many times.

    Args:
        caption:     full generated caption — used for the single CHAIR call.
        step_strs:   list of chosen token strings, one per decode step.
        chair:       initialised CHAIR evaluator.
        question_id: COCO image id (int) used to look up GT objects for hallu check.

    Returns:
        list of dicts with keys: step_type, is_object_onset, chair_hallu.
    """
    gt_objects: set[str] = set()
    if question_id is not None:
        gt_objects = set(chair.imid_to_objects.get(int(question_id), set()))

    n = len(step_strs)
    labels: list[dict] = [
        {"step_type": "non_object", "is_object_onset": False, "chair_hallu": False}
        for _ in range(n)
    ]

    # Single CHAIR call on the full caption.
    try:
        _, node_words_list, _, _ = chair.caption_to_words(caption)
    except Exception:
        return labels

    # Deduplicate while preserving first-occurrence order.
    seen: set[str] = set()
    target_words: list[str] = []
    for w in node_words_list:
        if w not in seen:
            seen.add(w)
            target_words.append(w)

    if not target_words:
        return labels

    # Walk token-by-token; find the first step each canonical word appears.
    found: set[str] = set()
    text = ""
    for step_idx, tok_str in enumerate(step_strs):
        text += tok_str
        text_lower = text.lower()
        for word in target_words:
            if word in found:
                continue
            if word in text_lower:
                found.add(word)
                labels[step_idx] = {
                    "step_type": "object_onset",
                    "is_object_onset": True,
                    "chair_hallu": word not in gt_objects,
                }
        if len(found) == len(target_words):
            break  # all words located — remaining steps are non_object

    return labels


def labels_to_rows(qid: int, labels: list[dict]) -> list[dict]:
    """Convert the per-step label list to a list of parquet-ready dicts."""
    return [
        {
            "question_id": int(qid),
            "step_index": int(i),
            "is_object_onset": bool(lbl["is_object_onset"]),
            "chair_hallu": bool(lbl["chair_hallu"]),
            "step_type": str(lbl["step_type"]),
        }
        for i, lbl in enumerate(labels)
    ]
