"""
VCD — Visual Contrastive Decoding.

Bài báo: "Hallucination Augmented Contrastive Learning for Multimodal
          Large Language Model"
         (CVPR 2024, arXiv 2312.06968)
         GitHub: https://github.com/zhaohengyuan1/Hallucination_augmented_contrastive_learning

Cách hoạt động:
  1. Nhánh positive: forward pass bình thường với ảnh gốc.
  2. Nhánh negative: cùng prompt, nhưng ảnh bị nhiễu bởi forward diffusion
     đến timestep `noise_step` (thường = 500).
     Ảnh nhiễu giữ cấu trúc tần số thấp nhưng mất semantic object — buộc
     negative branch ảo giác về nội dung.
  3. Contrastive logits (APC):
       cutoff = log(β) + max(pos_logits)
       cd = (1 + α) * pos - α * neg
       output = cd  nếu pos >= cutoff,  else -inf

Negative image được tạo theo công thức forward diffusion DDPM:
  x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,  ε ~ N(0, I)

Phương pháp này là nền tảng của LGVCD và TAVCD — hai method trong repo này
mở rộng VCD bằng cách thêm adaptive alpha controller.

Cách dùng:
    from baselines.vcd import VCDConfig, build_vcd_negative_image

    cfg = VCDConfig(noise_step=500, cd_alpha=0.5, cd_beta=0.1)
    image_tensor_cd = build_vcd_negative_image(image_tensor, cfg)
    # Sau đó truyền image_tensor_cd vào gen_kwargs["images_cd"]
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vcd_core.noise import add_diffusion_noise


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class VCDConfig:
    """Hyperparameter cho VCD.

    Args:
        noise_step: Timestep forward diffusion t ∈ [0, 999].
                    Lớn hơn → nhiều nhiễu → contrast mạnh hơn.
                    Giá trị mặc định 500 theo VCD paper.
        cd_alpha:   Contrastive strength α trong (1+α)·pos − α·neg.
        cd_beta:    APC cutoff β — chỉ giữ token có logit ≥ log(β) + max(pos).
    """
    noise_step: int = 500
    cd_alpha:   float = 0.5
    cd_beta:    float = 0.1


# ---------------------------------------------------------------------------
# Negative image builder
# ---------------------------------------------------------------------------

def build_vcd_negative_image(
    image_tensor: torch.Tensor,
    cfg: VCDConfig | None = None,
) -> torch.Tensor:
    """Áp forward diffusion lên ảnh gốc để tạo negative branch cho VCD.

    Args:
        image_tensor: Ảnh đã qua image_transform của model, shape [1, C, H, W].
                      Phải ở đúng device trước khi truyền vào.
        cfg:          VCDConfig. Nếu None dùng giá trị mặc định (noise_step=500).

    Returns:
        Tensor cùng shape với image_tensor, đã thêm nhiễu diffusion.
        Kết quả này được truyền vào gen_kwargs["images_cd"].
    """
    cfg = cfg or VCDConfig()
    return add_diffusion_noise(image_tensor, cfg.noise_step)


# ---------------------------------------------------------------------------
# gen_kwargs helper
# ---------------------------------------------------------------------------

def apply_vcd_to_gen_kwargs(
    gen_kwargs: dict,
    image_tensor_cd: torch.Tensor,
    cfg: VCDConfig | None = None,
) -> dict:
    """Gắn VCD fields vào gen_kwargs trước khi gọi model.generate().

    Thêm các key: images_cd, cd_alpha, cd_beta.
    Trả về gen_kwargs đã được cập nhật (in-place và return).

    Args:
        gen_kwargs:      Dict kwargs hiện tại chuẩn bị cho model.generate().
        image_tensor_cd: Output của build_vcd_negative_image().
        cfg:             VCDConfig.
    """
    cfg = cfg or VCDConfig()
    gen_kwargs["images_cd"] = image_tensor_cd
    gen_kwargs["cd_alpha"]  = cfg.cd_alpha
    gen_kwargs["cd_beta"]   = cfg.cd_beta
    return gen_kwargs
