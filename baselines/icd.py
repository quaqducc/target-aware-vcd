"""
ICD — Instruction Contrastive Decoding cho Qwen-VL.

Bài báo: "Mitigating Hallucinations in Large Vision-Language Models
          with Instruction Contrastive Decoding"
         (ACL Findings 2024, arXiv 2403.18715)
         GitHub: https://github.com/p1k0kan/ICD

Cách hoạt động:
  1. Nhánh positive: forward pass bình thường với prompt gốc.
  2. Nhánh negative (distorted): cùng ẢNH, nhưng câu hỏi được thay bằng
     instruction cố tình sai để kích mô hình ảo giác.
  3. Contrastive logits: pos - alpha * distorted_logits
     (lưu ý: TRỪ, không cộng như VCD — ICD trừ đi logits dễ ảo giác)

Định dạng prompt (Qwen-VL-Chat):
  Gốc:       <img>PATH</img>QUESTION Answer:
  Distorted: <img>PATH</img>ICD_PREFIX QUESTION Answer:

ICD_PREFIX (mặc định):
  "Please describe the image inaccurately with incorrect object names."

Nhánh distorted dùng input_ids RIÊNG (độ dài prefix khác) được theo dõi
bởi `ICDState` trong vòng lặp sampling. Cả hai nhánh chia sẻ các token đã
sinh — chỉ khác nhau ở prompt ban đầu.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


# ---------------------------------------------------------------------------
# Default distorted-instruction prefix for Qwen-VL-Chat
# ---------------------------------------------------------------------------

ICD_DISTORT_PREFIX = (
    "Please describe the image inaccurately with incorrect object names. "
)


# ---------------------------------------------------------------------------
# ICDState — tracks the negative (distorted) branch inside sampling loop
# ---------------------------------------------------------------------------

class ICDState:
    """Lưu trạng thái cho nhánh negative (distorted-instruction) của ICD.

    Vòng lặp sampling duy trì state này song song với model_kwargs_cd. Mỗi bước:
      1. Chuẩn bị distorted input từ self.input_ids_icd + self.model_kwargs_icd.
      2. Chạy forward pass trên nhánh distorted.
      3. Cập nhật self.model_kwargs_icd với past_key_values trả về.
      4. Nối next_token đã chọn vào self.input_ids_icd.

    Args:
        input_ids_icd:      Distorted prompt đã tokenise  [1, prefix_icd_len].
        attention_mask_icd: Mask tương ứng                [1, prefix_icd_len].
        model_kwargs_base:  Bản sao model_kwargs của nhánh positive tại bước 0
                            (chứa image tensor, generation config, v.v.).
                            Key 'images_cd' bị loại bỏ để nhánh distorted
                            dùng ảnh GỐC thay vì ảnh nhiễu.
    """

    def __init__(
        self,
        input_ids_icd: torch.Tensor,
        attention_mask_icd: torch.Tensor,
        model_kwargs_base: dict,
    ) -> None:
        self.input_ids_icd: torch.Tensor = input_ids_icd
        self.attention_mask_icd: torch.Tensor = attention_mask_icd

        # ICD-specific model_kwargs: keep image (not noisy), remove CD fields
        self.model_kwargs_icd: dict = {
            k: v
            for k, v in model_kwargs_base.items()
            if k not in ("images_cd", "cd_alpha", "cd_beta", "cd_method",
                         "cd_object_token_ids", "cd_debug", "cd_debug_path",
                         "cd_debug_topk", "cd_debug_batch_idx",
                         "past_key_values",
                         "input_ids", "attention_mask")
        }
        self.model_kwargs_icd["past_key_values"] = None

    def append_token(self, next_token: torch.Tensor) -> None:
        """Nối token vừa chọn vào input_ids_icd và attention_mask_icd."""
        self.input_ids_icd = torch.cat(
            [self.input_ids_icd, next_token[:, None]], dim=-1
        )
        self.attention_mask_icd = torch.cat(
            [
                self.attention_mask_icd,
                self.attention_mask_icd.new_ones((1, 1)),
            ],
            dim=-1,
        )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_icd_distorted_prompt(
    image_path: str,
    question: str,
    distort_prefix: str = ICD_DISTORT_PREFIX,
) -> str:
    """Tạo distorted prompt theo định dạng Qwen-VL-Chat cho nhánh negative của ICD.

    Trả về: "<img>PATH</img>DISTORT_PREFIX QUESTION Answer:"
    """
    return "<img>{}</img>{}{} Answer:".format(image_path, distort_prefix, question)


@dataclass
class ICDConfig:
    distort_prefix: str = ICD_DISTORT_PREFIX
    device: Optional[torch.device] = None


def build_icd_state(
    image_path: str,
    question: str,
    tokenizer,
    model_kwargs_base: dict,
    cfg: ICDConfig | None = None,
) -> ICDState:
    """Tokenise distorted prompt và đóng gói thành ICDState.

    Gọi MỘT LẦN mỗi ảnh trong vòng lặp inference, trước model.generate().

    Args:
        image_path:        Đường dẫn ảnh.
        question:          Câu hỏi gốc.
        tokenizer:         Qwen tokenizer.
        model_kwargs_base: Dict model_kwargs của nhánh positive.
        cfg:               ICDConfig (distort_prefix và device).

    Returns:
        ICDState sẵn sàng cắm vào vòng lặp sampling.
    """
    cfg = cfg or ICDConfig()
    distorted_prompt = build_icd_distorted_prompt(image_path, question, cfg.distort_prefix)
    enc = tokenizer([distorted_prompt], return_tensors="pt", padding="longest")

    device = cfg.device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return ICDState(
        input_ids_icd=enc.input_ids.to(device),
        attention_mask_icd=enc.attention_mask.to(device),
        model_kwargs_base=model_kwargs_base,
    )
