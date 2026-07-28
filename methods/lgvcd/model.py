"""LGVCD: mô hình gate + magnitude classifier (shared trunk hai đầu).

Kiến trúc: Linear(in_dim, 128) -> ReLU -> Dropout -> Linear(128, 64) -> ReLU -> Dropout
  gate head:  Linear(64, 1)             -> scalar logit (có kích hoạt hay không)
  mag head:   Linear(64, n_mag_classes) -> class logits trên alpha grid

Alpha tại inference: sigmoid(gate) * E[mag_class] * clip(alpha_clip)
"""

from __future__ import annotations

import torch
from torch import nn


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class AlphaGateMagnitudeClassifier(nn.Module):
    """Shared-trunk gate + magnitude classifier cho LGVCD."""

    def __init__(
        self,
        in_dim: int,
        n_mag_classes: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_mag_classes = int(n_mag_classes)

        # Trunk chung: nén đặc trưng từ in_dim → 128 → 64
        # Hai head cùng chia sẻ biểu diễn này trước khi tách ra
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 128),   # chiếu vào không gian ẩn 128 chiều
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),       # nén thêm xuống 64 chiều
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Gate head: xuất 1 scalar logit — quyết định "có cần CD không"
        self.head_gate_logit = nn.Linear(64, 1)

        # Magnitude head: xuất logit cho 10 lớp — quyết định "mạnh đến đâu"
        self.head_mag_logits = nn.Linear(64, self.n_mag_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Chạy qua trunk chung để lấy biểu diễn h ∈ ℝ^64
        h = self.trunk(x)

        # Gate logit: g_logit = w_g^T h + b_g, shape [B]
        gate_logit = self.head_gate_logit(h).squeeze(-1)

        # Magnitude logits: m = W_m h + b_m, shape [B, n_mag_classes]
        mag_logits = self.head_mag_logits(h)

        return gate_logit, mag_logits


# ---------------------------------------------------------------------------
# Runtime adapter
# ---------------------------------------------------------------------------

class _GateClassifierRuntime(nn.Module):
    """Bọc AlphaGateMagnitudeClassifier để xuất scalar alpha mỗi bước.

    alpha = sigmoid(gate) * E[mag_class]   (tùy chọn hard-gate và clip)
    """

    def __init__(
        self,
        core: AlphaGateMagnitudeClassifier,
        alpha_grid: tuple[float, ...],
        gate_threshold: float | None = None,
        alpha_clip: float | None = None,
    ) -> None:
        super().__init__()
        self.core = core

        # Ngưỡng hard-gate: nếu đặt, gate trở thành 0/1 thay vì continuous
        self.gate_threshold = gate_threshold

        # Giới hạn trên của alpha để tránh CD quá aggressive
        self.alpha_clip = alpha_clip

        # alpha_grid: 10 giá trị alpha ứng với 10 lớp magnitude
        # Không có 0 vì gate đã đảm nhiệm vai trò "tắt CD"
        self.register_buffer(
            "alpha_grid",
            torch.tensor(list(alpha_grid), dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_logit, mag_logits = self.core(x)

        # g = σ(g_logit) ∈ [0,1]: xác suất bước này cần CD
        gate = torch.sigmoid(gate_logit)

        # Hard-gate (tùy chọn): chuyển thành 0/1 cứng theo ngưỡng
        if self.gate_threshold is not None:
            gate = (gate >= self.gate_threshold).to(gate.dtype)

        # E[M] = Σ_k softmax(m_logits)[k] * v_k
        # — expectation của alpha qua phân phối xác suất ordinal
        grid = self.alpha_grid.to(device=mag_logits.device, dtype=mag_logits.dtype)
        mag_expect = (torch.softmax(mag_logits, dim=-1) * grid.unsqueeze(0)).sum(dim=-1)

        # alpha = gate * E[M]: gate đóng vai trò "cổng" kiểm soát độ mạnh
        alpha = gate * mag_expect

        # Clip để tránh alpha quá lớn gây mất fluency
        if self.alpha_clip is not None:
            alpha = alpha.clamp(min=-self.alpha_clip, max=self.alpha_clip)

        # Lưu để bên ngoài có thể đọc (debug print); dùng mean() để hỗ trợ batch > 1
        self._last_gate = float(gate.detach().mean().item())
        self._last_mag  = float(mag_expect.detach().mean().item())

        return alpha


# ---------------------------------------------------------------------------
# Regression variant (head_mag_raw: Linear(64, 1))
# ---------------------------------------------------------------------------

class _AlphaGateRegressionCore(nn.Module):
    """Shared-trunk gate + scalar magnitude head (regression variant).

    Dùng khi mag_objective='regression' trong checkpoint — xuất số thực trực tiếp
    thay vì phân phối trên alpha_grid. Lý do dùng classification thay vì regression:
    không có ground-truth alpha liên tục để supervise trực tiếp.
    """

    def __init__(self, in_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        # Trunk giống hệt classification variant
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),    nn.ReLU(), nn.Dropout(dropout),
        )
        self.head_gate_logit = nn.Linear(64, 1)   # gate head: giống trên
        self.head_mag_raw    = nn.Linear(64, 1)   # magnitude head: 1 scalar thay vì 10 lớp

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.head_gate_logit(h).squeeze(-1), self.head_mag_raw(h).squeeze(-1)


class _GateRegressionRuntime(nn.Module):
    """alpha = sigmoid(gate) * mag_raw  (optionally clipped)."""

    def __init__(
        self,
        core: _AlphaGateRegressionCore,
        gate_threshold: float | None = None,
        alpha_clip: float | None = None,
    ) -> None:
        super().__init__()
        self.core = core
        self.gate_threshold = gate_threshold
        self.alpha_clip = alpha_clip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_logit, mag = self.core(x)
        gate = torch.sigmoid(gate_logit)
        if self.gate_threshold is not None:
            gate = (gate >= self.gate_threshold).to(gate.dtype)
        alpha = gate * mag
        if self.alpha_clip is not None:
            alpha = alpha.clamp(min=-self.alpha_clip, max=self.alpha_clip)
        return alpha


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def load_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
    gate_threshold: float | None = None,
    alpha_clip: float | None = None,
) -> tuple[_GateClassifierRuntime | _GateRegressionRuntime, list[str]]:
    """Load checkpoint (classification hoặc regression), trả về (runtime_model, z_columns).

    z_columns: danh sách tên feature đã z-score — xác định thứ tự input cho model.
    """
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location=device)

    # z_columns: thứ tự feature phải khớp với lúc training
    z_columns: list[str] = list(ckpt["z_columns"])

    # Phân biệt checkpoint regression vs classification qua key trong ckpt
    mag_objective: str = ckpt.get("mag_objective", "classification")

    if mag_objective == "regression" or "head_mag_raw.weight" in ckpt.get("state_dict", {}):
        # Variant regression: mag head xuất 1 số thực
        core = _AlphaGateRegressionCore(in_dim=len(z_columns))
        core.load_state_dict(ckpt["state_dict"], strict=False)
        runtime: _GateClassifierRuntime | _GateRegressionRuntime = _GateRegressionRuntime(
            core=core,
            gate_threshold=gate_threshold,
            alpha_clip=alpha_clip,
        )
    else:
        # Variant classification (mặc định): mag head xuất phân phối 10 lớp
        alpha_grid: tuple[float, ...] = tuple(ckpt.get(
            "mag_alpha_grid",
            (-2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5),
        ))
        core_cls = AlphaGateMagnitudeClassifier(
            in_dim=len(z_columns),
            n_mag_classes=len(alpha_grid),
        )
        # strict=False: bỏ qua auxiliary heads (head_hallu_logit) chỉ dùng lúc training
        core_cls.load_state_dict(ckpt["state_dict"], strict=False)
        runtime = _GateClassifierRuntime(
            core=core_cls,
            alpha_grid=alpha_grid,
            gate_threshold=gate_threshold,
            alpha_clip=alpha_clip,
        )

    runtime.to(device).eval()
    return runtime, z_columns
