# DEPRECATED — LGVCD Checkpoints (10 Features, Old)

**Do not use these for new runs or thesis results.**

Feature set (10): H_pos, H_neg, delta_H, KL, p_pos_max, p_neg_max,
top1_logit_gap, momentum_delta_H, momentum_KL, rel_position
(missing: rank_chosen_pos, rank_chosen_neg, rank_gap)

| Model      | n_train_steps | Note |
|------------|---------------|------|
| blip2_opt  | 35 076         | evaluated in results_n700_server |
| llava      | 47 772         | evaluated in results_n700_server/n700 (Aug 31) |
| moondream2 | 103 301        | evaluated in results_n700_server |
| qwen2vl2b  | 41 100         | evaluated in results_n700_server |
| qwen_chat  | 11 180         | early/incomplete training |

Runs that used these: `results_n700_server/` (Aug 31 runs, lgvcd_n_features=10).
Current canonical checkpoints (13 features) are in `../lgvcd/`.
