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

    Algorithm: call chair.caption_to_words() on the incrementally reconstructed
    text.  Whenever a new canonical COCO word appears in the prefix, the current
    step is marked as object_onset.

    Args:
        caption:     full generated caption (used only for an initial scan to
                     decide which canonical words to track; actual step-by-step
                     detection is done on the incremental text).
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

    prev_node_words: set[str] = set()
    text = ""

    for step_idx, tok_str in enumerate(step_strs):
        text += tok_str
        try:
            _, node_words_list, _, _ = chair.caption_to_words(text)
        except Exception:
            continue

        current_node_words = set(node_words_list)
        new_words = current_node_words - prev_node_words

        if new_words:
            new_word = next(iter(new_words))
            is_hallu = new_word not in gt_objects
            labels[step_idx] = {
                "step_type": "object_onset",
                "is_object_onset": True,
                "chair_hallu": is_hallu,
            }

        prev_node_words = current_node_words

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
