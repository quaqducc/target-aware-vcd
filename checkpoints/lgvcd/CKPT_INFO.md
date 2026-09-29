# LGVCD Checkpoints — 10 Features (Current)

Feature set (10): H_pos, H_neg, delta_H, KL, p_pos_max, p_neg_max,
top1_logit_gap, momentum_delta_H, momentum_KL, rel_position

| Model      | n_train_steps | Evaluated in |
|------------|---------------|--------------|
| blip2_opt  | 35 076         | results_n700_server/blip2_opt_n700 |
| llava      | 47 772         | results_n700_server/n700 (Aug 31) + results/coco/llava (Sep 8) |
| moondream2 | 103 301        | results_n700_server/moondream2_n700 |
| qwen2vl2b  | 41 100         | results_n700_server/qwen2vl2b_n700 |
| qwen_chat  | 11 180         | results/coco/qwen_chat, results/voc/qwen_chat |

Use `--lgvcd-n-features 10` when loading.

> Old 13-feature checkpoints (internvl2, qwen) are in `../lgvcd_old/`.
