"""LGVCD: bộ điều khiển alpha có trạng thái theo từng caption.

Bọc mô hình gate+magnitude và feature extraction vào interface
mà vcd_core.sample yêu cầu:
  controller.begin_sample(max_steps_hint=...)
  alpha = controller.get_alpha(step, pos_logits, neg_logits)
  controller.commit_step_features(pos_logits, neg_logits, chosen_token_id)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor

from methods.lgvcd.model import load_checkpoint

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature extraction helpers (inline, no dependency on own-method/src)
# ---------------------------------------------------------------------------

_TOPK_DEFAULT = 50


def _topk_step_dict(
    pos_logits: Tensor,
    neg_logits: Tensor,
    chosen_token_id: int,
    topk: int,
) -> dict:
    """Lấy top-k logit của pos branch và giá trị neg tại cùng vị trí.

    Trả về dict chuẩn để extract_step_features() xử lý tiếp.
    Dùng cùng vị trí top-k của pos cho cả neg — đảm bảo so sánh tại đúng token.
    """
    # Đảm bảo logit là 1D (bỏ chiều batch nếu có)
    if pos_logits.dim() == 2:
        pos_logits = pos_logits[0]
    if neg_logits.dim() == 2:
        neg_logits = neg_logits[0]

    k = min(topk, int(pos_logits.numel()))

    # Lấy top-k theo pos branch
    pos_vals, pos_ids = torch.topk(pos_logits, k=k)

    # Lấy giá trị neg tại đúng các vị trí top-k của pos
    neg_vals = neg_logits[pos_ids]

    return {
        "chosen_token_id": int(chosen_token_id),
        "pos_topk": {
            "token_ids": pos_ids.cpu().tolist(),
            "logits": pos_vals.cpu().tolist(),
        },
        "neg_topk": {
            "token_ids": pos_ids.cpu().tolist(),  # cùng vị trí với pos
            "logits": neg_vals.cpu().tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveAlphaController:
    """Bộ dự đoán alpha có trạng thái theo từng caption cho LGVCD.

    Thứ tự gọi mỗi sample:
        controller.begin_sample()
        # bên trong vòng lặp model.generate:
        alpha = controller.get_alpha(step, pos_logits, neg_logits)
        controller.commit_step_features(pos_logits, neg_logits, chosen_token_id)
    """

    model: torch.nn.Module          # _GateClassifierRuntime đã load từ checkpoint
    stats: dict                     # thống kê mean/std từ feature_stats.json để z-score
    z_columns: list[str]            # thứ tự feature khớp với lúc training
    device: str = "cpu"
    topk: int = _TOPK_DEFAULT       # số logit top-k lấy để tính feature
    max_steps_hint: int = 512       # ước tính tổng số bước decode (cho rel_position)

    # Trạng thái nội tại — reset mỗi caption qua begin_sample()
    _step: int = field(default=0, init=False, repr=False)
    _delta_hist: list[float] = field(default_factory=list, init=False, repr=False)
    _kl_hist: list[float] = field(default_factory=list, init=False, repr=False)
    _last_alpha: float = field(default=0.0, init=False, repr=False)
    _alpha_trace: list[float] = field(default_factory=list, init=False, repr=False)

    def begin_sample(self, *, max_steps_hint: Optional[int] = None) -> None:
        """Reset trạng thái theo caption. Gọi một lần trước mỗi generate().

        Cần thiết vì delta_hist và kl_hist là lịch sử bước decode —
        không được mang sang caption kế tiếp.
        """
        self._step = 0
        self._delta_hist.clear()
        self._kl_hist.clear()
        self._last_alpha = 0.0
        self._alpha_trace.clear()
        if max_steps_hint is not None:
            self.max_steps_hint = int(max_steps_hint)

    @property
    def last_alpha(self) -> float:
        """Alpha được dự đoán tại bước decode gần nhất."""
        return self._last_alpha

    @property
    def alpha_trace(self) -> list[float]:
        """Toàn bộ lịch sử alpha qua các bước decode của caption hiện tại."""
        return list(self._alpha_trace)

    def get_alpha(self, step: int, pos_logits: Tensor, neg_logits: Tensor) -> float:
        """Dự đoán alpha cho bước decode hiện tại.

        Gọi trước khi tính contrastive logits trong VCDLogitsProcessor.__call__.
        Dùng greedy proxy (argmax pos_logits) làm chosen_token_id vì token thực
        chưa được chọn tại thời điểm này.
        """
        self._step = int(step)

        # Dùng argmax pos làm proxy chosen token (greedy decoding)
        chosen_proxy = int(torch.argmax(pos_logits if pos_logits.dim() == 1
                                        else pos_logits[0]).item())

        alpha = self._predict(pos_logits, neg_logits, chosen_proxy)
        self._last_alpha = alpha
        self._alpha_trace.append(alpha)
        return alpha

    def commit_step_features(
        self,
        pos_logits: Tensor,
        neg_logits: Tensor,
        chosen_token_id: int,
    ) -> None:
        """Cập nhật lịch sử delta_H / KL từ token thực sự được chọn.

        Gọi SAU khi token đã được sample/chọn. delta_H và KL được lưu
        để tính momentum feature ở các bước tiếp theo.
        """
        raw = self._extract(pos_logits, neg_logits, int(chosen_token_id))
        self._delta_hist.append(float(raw.get("delta_H", 0.0)))
        self._kl_hist.append(float(raw.get("KL", 0.0)))

    # -- private ---------------------------------------------------------------

    def _extract(
        self,
        pos_logits: Tensor,
        neg_logits: Tensor,
        chosen_token_id: int,
    ) -> dict:
        """Tính 13 feature cho bước hiện tại (online, tại inference time)."""
        from vcd_core.sampling_utils import extract_step_features  # type: ignore

        step_dict = _topk_step_dict(pos_logits, neg_logits, chosen_token_id, self.topk)
        return extract_step_features(
            step_dict,
            step_index=self._step,
            n_steps=max(self.max_steps_hint, self._step + 1),
            prior_delta_h=self._delta_hist,   # lịch sử delta_H các bước trước
            prior_kl=self._kl_hist,           # lịch sử KL các bước trước
        )

    def _predict(
        self,
        pos_logits: Tensor,
        neg_logits: Tensor,
        chosen_token_id: int,
    ) -> float:
        """Extract feature → z-score → MLP forward → scalar alpha."""
        from vcd_core.sampling_utils import zscore_row  # type: ignore

        # Tính 13 feature raw (chưa normalize)
        raw = self._extract(pos_logits, neg_logits, chosen_token_id)

        # Z-score dùng stats từ training set
        z = zscore_row(raw, self.stats)

        # Tạo tensor input theo đúng thứ tự z_columns
        x = torch.tensor(
            [[float(z[c]) for c in self.z_columns]],
            dtype=torch.float32,
            device=self.device,
        )

        # Forward qua _GateClassifierRuntime → scalar alpha
        with torch.no_grad():
            return float(self.model(x).item())


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_controller(
    checkpoint_path: str,
    stats_path: str,
    *,
    device: str = "cuda",
    topk: int = _TOPK_DEFAULT,
    gate_threshold: Optional[float] = None,
    alpha_clip: Optional[float] = None,
    max_steps_hint: int = 512,
) -> AdaptiveAlphaController:
    """Khởi tạo AdaptiveAlphaController từ đường dẫn checkpoint và stats.

    Args:
        checkpoint_path: đường dẫn file .pt lưu model weights + z_columns + alpha_grid
        stats_path:      đường dẫn feature_stats.json (mean/std để z-score)
        gate_threshold:  nếu đặt, gate trở thành hard 0/1 thay vì soft sigmoid
        alpha_clip:      giới hạn trên của alpha (mặc định 0.6 theo CLI)
    """
    # Load model và lấy z_columns từ checkpoint
    model, z_columns = load_checkpoint(
        checkpoint_path,
        device=device,
        gate_threshold=gate_threshold,
        alpha_clip=alpha_clip,
    )

    # Load stats để z-score feature tại inference
    with open(stats_path, encoding="utf-8") as fh:
        stats = json.load(fh)

    logger.info(
        "LGVCD controller loaded: ckpt=%s  z_cols=%d  gate_thr=%s  alpha_clip=%s",
        checkpoint_path, len(z_columns), gate_threshold, alpha_clip,
    )

    return AdaptiveAlphaController(
        model=model,
        stats=stats,
        z_columns=z_columns,
        device=device,
        topk=topk,
        max_steps_hint=max_steps_hint,
    )
