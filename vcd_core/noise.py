"""Diffusion noise for the VCD negative image branch (from VCD paper utils)."""

from __future__ import annotations

import torch

# Số bước diffusion tổng cộng — theo DDPM standard (Ho et al., 2020)
_NUM_DIFFUSION_STEPS = 1000


def add_diffusion_noise(image_tensor: torch.Tensor, noise_step: int) -> torch.Tensor:
    """Forward-diffuse image_tensor đến timestep noise_step.

    Áp dụng quá trình forward diffusion của DDPM để tạo ảnh nhiễu
    dùng làm negative branch trong VCD. Ảnh nhiễu giữ lại low-level texture
    nhưng mất semantic object — contrastive signal đúng hướng.

    Công thức:
        x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε,   ε ~ N(0, I)
        ᾱ_t = Π_{s=1}^{t} α_s,   α_s = 1 - β_s

    Args:
        image_tensor: Ảnh gốc (clean), shape [B, C, H, W] hoặc [C, H, W].
        noise_step:   Timestep t ∈ [0, 999]. Lớn hơn → nhiều nhiễu hơn.
                      VCD paper dùng 500 — đủ nhiễu để xóa semantic nhưng
                      còn giữ cấu trúc tần số thấp.

    Returns:
        Ảnh nhiễu cùng shape với input.
    """
    # Tạo lịch trình beta theo sigmoid schedule (smooth hơn linear)
    # β_t ∈ [1e-5, 0.5e-2] — giữ nhiễu ở mức vừa phải
    betas = torch.linspace(-6, 6, _NUM_DIFFUSION_STEPS)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5

    # α_t = 1 - β_t: xác suất "giữ tín hiệu gốc" tại bước t
    alphas = 1 - betas

    # ᾱ_t = Π_{s=0}^{t} α_s: tích lũy — giảm dần từ ~1 về ~0 theo t
    alphas_prod = torch.cumprod(alphas, dim=0)

    # Hệ số pha trộn ảnh gốc: √ᾱ_t
    alphas_bar_sqrt = torch.sqrt(alphas_prod)

    # Hệ số nhiễu Gaussian: √(1 - ᾱ_t)
    one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)

    def _q_x(x_0: torch.Tensor, t: int) -> torch.Tensor:
        """Sample x_t từ q(x_t | x_0) theo reparameterization trick."""
        noise = torch.randn_like(x_0)  # ε ~ N(0, I)
        return alphas_bar_sqrt[t] * x_0 + one_minus_alphas_bar_sqrt[t] * noise

    return _q_x(image_tensor.clone(), int(noise_step))
