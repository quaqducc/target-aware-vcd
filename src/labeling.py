"""Grid-search alpha labeling for each object-onset step.

For each onset step we try every alpha in MAG_ALPHA_GRID and select the one that
best satisfies the training objective:
  - hallu=True  → find alpha where chosen token is NO LONGER argmax (suppression)
  - hallu=False → find alpha where chosen token REMAINS argmax (amplification)

CD formula: logit_cd[i] = (1 + α) * logit_pos[i] - α * logit_neg[i]

neg_topk is stored with the SAME token positions as pos_topk (align_pos mode), so
neg_topk["logits"][r] is the neg-branch logit for the token at rank r in pos top-k.
"""

from __future__ import annotations

MAG_ALPHA_GRID: tuple[float, ...] = (-2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5)


def _cd_logit(pos: float, neg: float, alpha: float) -> float:
    return (1.0 + alpha) * pos - alpha * neg


def _chosen_is_argmax(
    alpha: float,
    pos_c: float,
    neg_c: float,
    pos_logits: list[float],
    neg_logits: list[float],
    rank_c: int,
) -> bool:
    """Return True iff chosen token has the highest CD logit at this alpha."""
    cd_c = _cd_logit(pos_c, neg_c, alpha)
    for i, (p, n) in enumerate(zip(pos_logits, neg_logits)):
        if i == rank_c:
            continue
        if _cd_logit(p, n, alpha) > cd_c:
            return False
    return True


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

    Returns a dict with:
        alpha_target        float or None
        loss_weight         float  (0 → don't train on this row)
        label_status        str    (diagnostic)
        feasible_alpha_count int
    """
    if step_type != "object_onset":
        return {
            "alpha_target": None,
            "loss_weight": 0.0,
            "label_status": "non_onset",
            "feasible_alpha_count": 0,
        }

    pos_topk = step.get("pos_topk", {})
    neg_topk = step.get("neg_topk", {})
    chosen_id = step.get("chosen_token_id")

    pos_ids: list[int] = pos_topk.get("token_ids", [])
    pos_logits: list[float] = pos_topk.get("logits", [])
    neg_logits: list[float] = neg_topk.get("logits", [])

    if not pos_ids or chosen_id is None or not pos_logits or not neg_logits:
        return {
            "alpha_target": None,
            "loss_weight": 0.0,
            "label_status": "missing_topk",
            "feasible_alpha_count": 0,
        }

    try:
        rank_c = list(pos_ids).index(int(chosen_id))
    except ValueError:
        return {
            "alpha_target": None,
            "loss_weight": 0.0,
            "label_status": "chosen_not_in_topk",
            "feasible_alpha_count": 0,
        }

    pos_c = pos_logits[rank_c]
    neg_c = neg_logits[rank_c] if rank_c < len(neg_logits) else pos_c

    if chair_hallu:
        # Suppression: find alphas where chosen is NOT argmax
        feasible = [
            a for a in MAG_ALPHA_GRID
            if not _chosen_is_argmax(a, pos_c, neg_c, pos_logits, neg_logits, rank_c)
        ]
        if not feasible:
            return {
                "alpha_target": None,
                "loss_weight": 0.0,
                "label_status": "no_suppressive_alpha",
                "feasible_alpha_count": 0,
            }
        # Pick alpha that minimises CD logit of chosen (strongest suppression)
        best = min(feasible, key=lambda a: _cd_logit(pos_c, neg_c, a))
        return {
            "alpha_target": float(best),
            "loss_weight": 1.0,
            "label_status": "labeled_hallu",
            "feasible_alpha_count": len(feasible),
        }
    else:
        # Amplification: find alphas where chosen REMAINS argmax
        feasible = [
            a for a in MAG_ALPHA_GRID
            if _chosen_is_argmax(a, pos_c, neg_c, pos_logits, neg_logits, rank_c)
        ]
        if not feasible:
            return {
                "alpha_target": None,
                "loss_weight": 0.0,
                "label_status": "no_feasible_alpha",
                "feasible_alpha_count": 0,
            }
        # Pick most positive alpha (strongest amplification, chosen still wins)
        best = max(feasible)
        return {
            "alpha_target": float(best),
            "loss_weight": 1.0,
            "label_status": "labeled_correct",
            "feasible_alpha_count": len(feasible),
        }
