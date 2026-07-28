"""TAVCD: bộ điều khiển alpha có trạng thái theo từng caption.

Bọc AlphaMLP với buffer lịch sử 5 bước để sản sinh alpha theo từng bước decode.

Interface (tương thích với slot alpha_controller của vcd_core.sample):
    controller.begin_sample()
    alpha = controller.get_alpha(step, pos_logits, neg_logits)  -> float
    controller.commit_step_features(pos_logits, neg_logits, chosen_token_id)  # no-op
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Optional

import torch

from methods.tavcd.model import AlphaMLP, load_checkpoint

logger = logging.getLogger(__name__)

_HIST_LEN = 5   # look-back window W
_TAU_C    = 20  # tau_t = t / (t + TAU_C)


# ---------------------------------------------------------------------------
# History buffer  (group c features)
# ---------------------------------------------------------------------------

class _HistoryBuffer:
    def __init__(self) -> None:
        self._h_pos:  deque[float] = deque(maxlen=_HIST_LEN)
        self._top1:   deque[int]   = deque(maxlen=_HIST_LEN)
        self._is_obj: deque[bool]  = deque(maxlen=_HIST_LEN)

    def update(self, h_pos: float, top1_idx: int, is_obj: bool) -> None:
        self._h_pos.append(h_pos)
        self._top1.append(top1_idx)
        self._is_obj.append(is_obj)

    def query(self) -> tuple[float, float, float, float]:
        """Trả về (H̄_pos, sd_H, rho_obj, rho_uniq)."""
        if self._h_pos:
            arr    = list(self._h_pos)
            h_mean = sum(arr) / len(arr)
            h_std  = (sum((x - h_mean) ** 2 for x in arr) / len(arr)) ** 0.5
        else:
            h_mean = h_std = 0.0
        rho_obj  = sum(self._is_obj) / len(self._is_obj) if self._is_obj else 0.0
        rho_uniq = len(set(self._top1)) / len(self._top1) if self._top1 else 0.0
        return h_mean, h_std, rho_obj, rho_uniq


# ---------------------------------------------------------------------------
# Entropy helper
# ---------------------------------------------------------------------------

def _entropy_softmax(x: torch.Tensor) -> torch.Tensor:
    x = x - x.max(dim=-1, keepdim=True).values
    p = torch.softmax(x, dim=-1)
    return -(p * (p + 1e-10).log()).sum(dim=-1)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class TavcdController:
    """Bộ điều khiển alpha theo từng caption cho TAVCD.

    alpha_t = alpha_base * (keep - flip) * 2 * w_raw
      trong đó sign ∈ {flip, neutral, keep} được AlphaMLP dự đoán.
    """

    def __init__(
        self,
        checkpoint_path: str,
        topk: int = 32,
        alpha_base: float = 0.5,
        device: Optional[str] = None,
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self.topk             = int(topk)
        self.alpha_base       = float(alpha_base)
        self._device_hint     = device
        self._model: Optional[AlphaMLP] = None
        self._hist   = _HistoryBuffer()
        self._step_i = 0

    def begin_sample(self, **kwargs) -> None:
        """Reset trạng thái theo caption. Gọi một lần trước mỗi generate()."""
        self._hist   = _HistoryBuffer()
        self._step_i = 0

    @torch.no_grad()
    def get_alpha(
        self,
        step: int,
        pos: torch.Tensor,   # [1, vocab]
        neg: torch.Tensor,   # [1, vocab]
    ) -> float:
        """Dự đoán alpha cho bước decode hiện tại và cập nhật lịch sử."""
        device = pos.device
        self._ensure_loaded(device)
        K = self.topk

        # top-K aligned slice
        topk_idx  = pos.topk(K, dim=-1).indices        # [1, K]
        pos_topk  = pos.gather(-1, topk_idx)           # [1, K]
        neg_topk  = neg.gather(-1, topk_idx)           # [1, K]

        # group (a): z-score normalise
        sig_p    = pos_topk.std(dim=-1, keepdim=True).clamp_min(1e-6)
        sig_n    = neg_topk.std(dim=-1, keepdim=True).clamp_min(1e-6)
        pos_norm = (pos_topk - pos_topk.mean(dim=-1, keepdim=True)) / sig_p
        neg_norm = (neg_topk - neg_topk.mean(dim=-1, keepdim=True)) / sig_n
        obj_mask = torch.zeros_like(pos_norm)           # no obj_mask at inference

        # group (b): entropy + sharpness + alpha_0
        h_pos_full = _entropy_softmax(pos).unsqueeze(-1)
        h_neg_full = _entropy_softmax(neg).unsqueeze(-1)
        h_k_pos    = _entropy_softmax(pos_topk).unsqueeze(-1)
        h_k_neg    = _entropy_softmax(neg_topk).unsqueeze(-1)
        sharpness  = (pos_topk[:, :1] - pos_topk[:, 1:2]) / sig_p
        alpha_col  = pos.new_full((1, 1), self.alpha_base)

        # group (c): history
        h_bar, sd_h, rho_obj, rho_uniq = self._hist.query()
        t   = float(self._step_i)
        tau = pos.new_full((1, 1), t / (t + _TAU_C))
        hist_feats = torch.tensor(
            [[h_bar, sd_h, rho_obj, rho_uniq]],
            dtype=pos.dtype, device=device,
        )

        feat = torch.cat(
            [pos_norm, neg_norm, obj_mask,
             h_pos_full, h_neg_full, h_k_pos, h_k_neg,
             sharpness, alpha_col, hist_feats, tau],
            dim=-1,
        ).float()   # [1, 3K+11]

        sign_logits, w_raw = self._model(feat)
        sign    = sign_logits.argmax(dim=-1)            # {0=flip, 1=neutral, 2=keep}
        w       = 2.0 * w_raw.squeeze(-1)               # ∈ (0, 2)
        flip    = (sign == 0).float()
        keep    = (sign == 2).float()
        alpha   = float((self.alpha_base * w * (keep - flip))[0].item())

        top1_idx = int(topk_idx[0, 0].item())
        self._hist.update(float(h_pos_full[0, 0].item()), top1_idx, False)
        self._step_i += 1

        return alpha

    def commit_step_features(
        self,
        pos: torch.Tensor,
        neg: torch.Tensor,
        chosen_token_id: int,
    ) -> None:
        """No-op: lịch sử đã được cập nhật bên trong get_alpha()."""

    # -- private ---------------------------------------------------------------

    def _ensure_loaded(self, device: torch.device) -> None:
        if self._model is not None:
            return
        dev_str = self._device_hint or str(device)
        self._model, _, _, _ = load_checkpoint(self._checkpoint_path, device=dev_str)
        logger.info("TAVCD checkpoint loaded: %s", self._checkpoint_path)
