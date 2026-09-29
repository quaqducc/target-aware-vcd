"""Grid-search alpha labeling for each object-onset step.

Every onset step is labelled with the target-promotion objective: find the
alpha values in MAG_ALPHA_GRID that place a ground-truth token g* at rank 1 of
the CD-adjusted logits, and keep the largest one.
  - correct onset       → g* is the generated token itself (it is a GT object)
  - hallucination onset → g* is the GT-object token with the highest positive-branch
                          logit among the logged top-K positions

Steps where no grid alpha promotes g* (or where no GT token is in the top-K) are
loss-masked: they are structurally uncorrectable within the logged support.

CD formula: logit_cd[i] = (1 + α) * logit_pos[i] - α * logit_neg[i]

Supports both neg_topk modes:
  - align_pos:   neg_topk["token_ids"] == pos_topk["token_ids"] (same positions)
  - independent: neg_topk independently sorted; lookup by token_id, fallback to
                 minimum neg logit for pos tokens absent from neg top-k.
"""

from __future__ import annotations

MAG_ALPHA_GRID: tuple[float, ...] = (
    -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.8, -2.6, -2.4, -2.2,
    -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2,
     0.2,  0.4,  0.6,  0.8,  1.0,  1.2,  1.4,  1.6,  1.8,  2.0,
     2.2,  2.4,  2.6,  2.8,  3.0,  3.2,  3.4,  3.6,  3.8,  4.0,
)

# Sub-word pieces shorter than this (e.g. "a", "b") prefix too many category names
# to identify a GT object reliably.
_MIN_GT_PIECE_LEN = 2


def _cd_logit(pos: float, neg: float, alpha: float) -> float:
    return (1.0 + alpha) * pos - alpha * neg


def _is_argmax(
    alpha: float,
    idx: int,
    pos_logits: list[float],
    neg_logits: list[float],
) -> bool:
    """Return True iff token at `idx` has the highest CD logit at this alpha."""
    cd_target = _cd_logit(pos_logits[idx], neg_logits[idx], alpha)
    for i, (p, n) in enumerate(zip(pos_logits, neg_logits)):
        if i != idx and _cd_logit(p, n, alpha) > cd_target:
            return False
    return True


def _promoting_alphas(idx: int, pos_logits: list[float], neg_logits: list[float]) -> list[float]:
    return [a for a in MAG_ALPHA_GRID if _is_argmax(a, idx, pos_logits, neg_logits)]


def _gt_surface_forms(gt_objects: set, chair) -> set[str]:
    """All CHAIR surface words (synonyms included) that map to a GT object of the image."""
    synonyms = getattr(chair, "inverse_synonym_dict", {}) or {}
    forms = {surface for surface, canonical in synonyms.items() if canonical in gt_objects}
    forms.update(gt_objects)
    return {f.lower() for f in forms}


def _topk_token_strings(pos_topk: dict, pos_ids: list[int], tokenizer) -> list[str]:
    strs = pos_topk.get("token_strs")
    if strs and len(strs) == len(pos_ids):
        return [str(s) for s in strs]
    if tokenizer is None:
        raise ValueError(
            "pos_topk has no token_strs and no tokenizer was given; "
            "pass the model tokenizer (e.g. --model-path) to decode top-K ids"
        )
    return [tokenizer.decode([int(tid)]) for tid in pos_ids]


def _starts_gt_object(token_str: str, gt_forms: set[str]) -> bool:
    piece = token_str.strip().lower()
    if len(piece) < _MIN_GT_PIECE_LEN or not piece.isalpha():
        return False
    return any(form.startswith(piece) for form in gt_forms)


def _best_gt_index(
    token_strs: list[str],
    pos_logits: list[float],
    gt_forms: set[str],
    exclude_idx: int,
) -> int | None:
    """Index of the GT-object token with the highest positive-branch logit, if any."""
    candidates = [
        i for i, s in enumerate(token_strs)
        if i != exclude_idx and _starts_gt_object(s, gt_forms)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda i: pos_logits[i])


def _unlabelled(status: str) -> dict:
    return {
        "alpha_target": None,
        "loss_weight": 0.0,
        "label_status": status,
        "feasible_alpha_count": 0,
    }


def label_row_for_step(
    step: dict,
    *,
    step_type: str,
    chair_hallu: bool,
    gt_objects: set,
    chair,
    tokenizer,
) -> dict:
    """Compute the oracle alpha label for a single decode step.

    `chair` supplies the synonym table used to recognise GT-object tokens; `tokenizer`
    is only needed when the logged pos_topk lacks token_strs (raises ValueError then).

    Returns a dict with:
        alpha_target        float or None
        loss_weight         float  (0 → don't train on this row)
        label_status        str    (diagnostic)
        feasible_alpha_count int
    """
    if step_type != "object_onset":
        return _unlabelled("non_onset")

    pos_topk = step.get("pos_topk", {})
    neg_topk = step.get("neg_topk", {})
    chosen_id = step.get("chosen_token_id")

    pos_ids: list[int] = pos_topk.get("token_ids", [])
    pos_logits: list[float] = pos_topk.get("logits", [])
    neg_ids_raw: list[int] = neg_topk.get("token_ids", [])
    neg_logits_raw: list[float] = neg_topk.get("logits", [])

    if not pos_ids or chosen_id is None or not pos_logits or not neg_logits_raw:
        return _unlabelled("missing_topk")

    # Build neg logit lookup by token_id — works for both align_pos and independent.
    # For pos tokens absent from neg top-k, fall back to the minimum neg logit.
    neg_by_id = dict(zip(neg_ids_raw, neg_logits_raw))
    neg_fallback = neg_logits_raw[-1]
    neg_logits: list[float] = [neg_by_id.get(tid, neg_fallback) for tid in pos_ids]

    try:
        chosen_idx = list(pos_ids).index(int(chosen_id))
    except ValueError:
        return _unlabelled("chosen_not_in_topk")

    if chair_hallu:
        gt_forms = _gt_surface_forms(gt_objects, chair)
        token_strs = _topk_token_strings(pos_topk, pos_ids, tokenizer)
        target_idx = _best_gt_index(token_strs, pos_logits, gt_forms, chosen_idx)
        if target_idx is None:
            return _unlabelled("no_gt_in_topk")
        labelled_status, empty_status = "labeled_hallu", "no_promoting_alpha"
    else:
        target_idx = chosen_idx
        labelled_status, empty_status = "labeled_correct", "no_feasible_alpha"

    feasible = _promoting_alphas(target_idx, pos_logits, neg_logits)
    if not feasible:
        return _unlabelled(empty_status)
    return {
        "alpha_target": float(max(feasible)),
        "loss_weight": 1.0,
        "label_status": labelled_status,
        "feasible_alpha_count": len(feasible),
    }
