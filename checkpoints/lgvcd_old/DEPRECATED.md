# DEPRECATED — LGVCD Checkpoints (13 Features, Old)

**Not used in current experiments. Do not load without explicit intent.**

Feature set (13): H_pos, H_neg, delta_H, KL, p_pos_max, p_neg_max,
top1_logit_gap, rank_chosen_pos, rank_chosen_neg, rank_gap,
momentum_delta_H, momentum_KL, rel_position

| Model     | n_train_steps |
|-----------|---------------|
| internvl2 | 901 372        |
| qwen      | 678 467        |

Would require `--lgvcd-n-features 13` to load.
Current 10-feature checkpoints are in `../lgvcd/`.
