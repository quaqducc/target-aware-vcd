# LGVCD Checkpoints — 13 Features (Canonical)

Feature set (13): H_pos, H_neg, delta_H, KL, p_pos_max, p_neg_max,
top1_logit_gap, rank_chosen_pos, rank_chosen_neg, rank_gap,
momentum_delta_H, momentum_KL, rel_position

| Model     | n_train_steps | feature_stats columns |
|-----------|---------------|----------------------|
| internvl2 | 901 372        | 13 (with `columns` field) |
| qwen      | 678 467        | 13 (with `columns` field) |

These are the production checkpoints. Use `--lgvcd-n-features 13` when loading.

> Old 10-feature checkpoints (blip2_opt, llava, moondream2, qwen2vl2b, qwen_chat)
> are in `../lgvcd_old/` — do NOT use those for new runs.
