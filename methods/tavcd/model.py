"""TAVCD: MLP sign-and-scale (AlphaMLP).

Đầu vào mỗi bước: [B, 3K+11]  (K=topk, mặc định 32 → 107 chiều)

  Nhóm (a) [3K] — hình học top-K đã căn chỉnh:
    pos_norm[K]   logit pos z-score (top-K theo rank pos)
    neg_norm[K]   logit neg căn chỉnh, z-score cùng token ids
    obj_mask[K]   1 nếu token thuộc từ vựng COCO-80

  Nhóm (b) [6] — entropy / sharpness:
    H(p), H(n)        entropy Shannon full-vocab, nhánh pos và neg
    H(p^K), H(n^K)    entropy slice top-K (renormalized)
    g_t               sharpness = (pos[0] - pos[1]) / sigma_p
    alpha_0           hệ số base (truyền vào như kênh feature)

  Nhóm (c) [5] — lịch sử ngắn hạn (cửa sổ W=5):
    H̄_pos, sd_H       trung bình và std H(p) qua W bước gần nhất
    rho_obj           tỉ lệ token argmax gần đây là COCO object
    rho_uniq          token top-1 độc nhất trong cửa sổ / W
    tau_t             t / (t + 20)  — chỉ số bước được chuẩn hóa

Đầu ra:
    sign_logits [B, 3]   {0=flip, 1=neutral, 2=keep}
    w_raw       [B, 1]   sigmoid output ∈ (0, 1)

Inference: alpha_t = alpha_0 * (keep - flip) * 2*w_raw  ∈ (-2*alpha_0, +2*alpha_0)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class AlphaMLP(nn.Module):
    """MLP sign-and-scale để dự đoán alpha theo từng bước cho TAVCD."""

    def __init__(self, topk: int = 32, input_dim: Optional[int] = None) -> None:
        super().__init__()
        if input_dim is None:
            input_dim = 3 * topk + 11
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.sign_head  = nn.Linear(32, 3)
        self.scale_head = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args: x [B, 3K+11]. Trả về: (sign_logits [B,3], w_raw [B,1])."""
        h = self.backbone(x)
        return self.sign_head(h), self.scale_head(h)


def load_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
) -> tuple[AlphaMLP, int, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Load AlphaMLP từ file .pt. Trả về (model, topk, feat_mu, feat_std)."""
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location=device)
    topk      = int(ckpt.get("topk", 32))
    input_dim = int(ckpt.get("input_dim", 3 * topk + 11))
    model = AlphaMLP(topk=topk, input_dim=input_dim)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    feat_mu  = ckpt.get("feat_mu")
    feat_std = ckpt.get("feat_std")
    if feat_mu is not None:
        feat_mu  = feat_mu.to(device)
        feat_std = feat_std.to(device)
    return model, topk, feat_mu, feat_std
