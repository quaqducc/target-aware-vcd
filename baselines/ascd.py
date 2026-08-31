"""
ASCD — Attention-Steerable Contrastive Decoding cho Vision-Language Models (LLaVA-1.5, Qwen-VL).

Bài báo: "ASCD: Attention-Steerable Contrastive Decoding for Reducing Hallucination in MLLM"
         (AAAI 2026 Poster, arXiv: 2410.02195)
         GitHub: https://github.com/BroJunn/ASCD

Cách hoạt động:
  1. Nhánh Positive (Positive Steering):
     - Kích hoạt trên các đầu chú ý hướng văn bản (text-centric heads H_pos) đã được mined trước đó.
     - Công thức tăng cường chú ý: A_h = A_h + alpha_pos * |A_h|  với (l, h) in H_pos.
  2. Nhánh Negative (Negative Steering):
     - Xác định k_vis (kappa_vis %) các visual tokens quan trọng nhất (V_crit) dựa trên tổng điểm attention.
     - Giảm trọng số chú ý của các visual tokens này: A_h(v) = A_h(v) - alpha_neg * |A_h(v)|  với v in V_crit.
  3. Contrastive Decoding & Truncation (APC):
     - Trừ logits/probs giữa 2 nhánh đã steered và áp dụng bộ lọc Plausibility Constraint (APC).

Lưu ý kỹ thuật:
  - ASCD can thiệp trực tiếp vào ma trận Attention Weights (A_h) nên bắt buộc mô hình phải
    được nạp ở chế độ `attn_implementation="eager"` (không tương thích trực tiếp với FlashAttention-2/SDPA).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

_LOGGER = logging.getLogger(__name__)


def _get_layers(model):
    """Trích xuất danh sách Transformer layers từ đa dạng kiến trúc VLM/LLM.
    
    Hỗ trợ:
      - Qwen2-VL / Qwen-VL / Qwen1.5-VL
      - HuggingFace LLaVA (LlavaForConditionalGeneration, LlavaNext)
      - LLaVA gốc (haotian-liu/LLaVA)
      - LLaMA / Mistral / Gemma / GPT-NeoX
    """
    # Nếu mô hình bị bọc bởi PEFT / Accelerate
    if hasattr(model, "base_model"):
        model = model.base_model

    # Danh sách các đường dẫn attribute phổ biến đến Transformer Layers
    candidates = [
        # 1. HuggingFace LLaVA / LLaVA-NeXT (model.language_model.model.layers)
        lambda m: getattr(getattr(getattr(m, "language_model", None), "model", None), "layers", None),
        lambda m: getattr(getattr(m, "language_model", None), "layers", None),

        # 2. Qwen2-VL / LLaMA / Mistral / LLaVA gốc (model.model.layers)
        lambda m: getattr(getattr(m, "model", None), "layers", None),
        lambda m: getattr(m, "layers", None),

        # 3. Qwen-VL gốc / Qwen-7B / Bloom / GPT2 (model.transformer.h hoặc model.transformer.layers)
        lambda m: getattr(getattr(m, "transformer", None), "h", None),
        lambda m: getattr(getattr(m, "transformer", None), "layers", None),

        # 4. Cấu trúc Decoder-only khác (model.decoder.layers)
        lambda m: getattr(getattr(m, "decoder", None), "layers", None),
    ]

    # Duyệt qua từng đường dẫn cho đến khi tìm thấy danh sách layers hợp lệ
    for get_cand in candidates:
        try:
            layers = get_cand(model)
            if layers is not None and hasattr(layers, "__len__") and len(layers) > 0:
                return layers
        except Exception:
            continue

    raise RuntimeError(
        f"ASCDController: Không thể tự động xác định Transformer layers cho mô hình kiểu `{type(model).__name__}`. "
        "Vui lòng kiểm tra lại cấu trúc language model của mô hình này."
    )


class ASCDController:
    """Bộ điều khiển Attention-Steerable Contrastive Decoding (ASCD).

    Can thiệp trực tiếp vào ma trận Attention Weights ở các bước forward pass để thực hiện:
      1. Positive Steering: Tăng cường trọng số chú ý của các text-centric heads (H_pos).
      2. Negative Steering: Giảm trọng số chú ý tại các visual tokens quan trọng nhất (V_crit).

    Mô hình có 3 trạng thái điều khiển (self._mode):
      - "off": Chạy forward nguyên bản của mô hình.
      - "positive": Áp dụng Positive Steering cho nhánh Positive.
      - "negative": Áp dụng Negative Steering cho nhánh Negative.

    Args:
        model:                  Mô hình MLLM (LLaVA-1.5 hoặc Qwen-VL).
        heads_json:             Đường dẫn tới file JSON chứa danh sách text-centric heads (H_pos).
        alpha_pos:              Lực lái tích cực alpha_pos (mặc định 0.6 cho LLaVA, 0.7 cho LLaVA-NeXT).
        alpha_neg:              Lực lái tiêu cực alpha_neg (mặc định 1.0).
        kappa_vis:              Tỷ lệ visual tokens quan trọng bị lọc kappa_vis (mặc định 0.1, tức top 10%).
        fallback_heads:         Dict dự phòng nếu file heads_json không tồn tại {layer_idx: [head_indices]}.
        image_token_start_idx: Chỉ số bắt đầu của chuỗi token ảnh trong sequence (nếu biết trước).
        image_token_end_idx:   Chỉ số kết thúc của chuỗi token ảnh trong sequence (nếu biết trước).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        heads_json: Optional[str] = None,
        alpha_pos: float = 0.6,
        alpha_neg: float = 1.0,
        kappa_vis: float = 0.1,
        fallback_heads: Optional[Dict[int, List[int]]] = None,
        image_token_start_idx: Optional[int] = None,
        image_token_end_idx: Optional[int] = None,
    ) -> None:
        self.model = model
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
        self.kappa_vis = float(kappa_vis)
        self.image_token_start_idx = image_token_start_idx
        self.image_token_end_idx = image_token_end_idx

        self._mode = "off"  # Trạng thái điều khiển: "off", "positive", "negative"
        self._original_forwards: Dict[int, object] = {}

        # 1. Nạp danh sách text-centric heads (H_pos)
        self.text_heads = self._load_heads(heads_json, fallback_heads)
        if not self.text_heads:
            _LOGGER.warning(
                "ASCDController: Không tìm thấy text-centric heads. "
                "Cần truyền heads_json hoặc fallback_heads để kích hoạt Positive Steering."
            )

        # 2. Lấy danh sách layers và bọc (patch) hàm forward
        self.layers = _get_layers(model)
        self._patch_attention_layers()

        _LOGGER.info(
            "ASCDController đã khởi tạo thành công: layers_patched=%d, text_heads_count=%d, "
            "alpha_pos=%.2f, alpha_neg=%.2f, kappa_vis=%.2f",
            len(self.layers),
            sum(len(v) for v in self.text_heads.values()),
            self.alpha_pos,
            self.alpha_neg,
            self.kappa_vis,
        )

    @staticmethod
    def _load_heads(
        heads_json: Optional[str],
        fallback: Optional[Dict[int, List[int]]],
        top_k_heads: int = 32,
    ) -> Dict[int, List[int]]:
        """Nạp cấu hình text-centric heads từ file PyTorch (.pt) hoặc (.json).

        Hỗ trợ đọc trực tiếp file .pt từ repository ASCD chính thức.

        Args:
            heads_json:  Đường dẫn file .pt hoặc .json.
            fallback:    Dict dự phòng.
            top_k_heads: Số lượng text-centric heads cần chọn nếu file .pt là ma trận score 2D.

        Returns:
            Dict[int, List[int]] map từ layer_idx -> danh sách head_idx.
        """
        if heads_json is not None:
            p = Path(heads_json)
            if p.exists():
                # ─── 1. XỬ LÝ FILE .PT (PyTorch) ───
                if p.suffix == ".pt":
                    data = torch.load(p, map_location="cpu")

                    # Trường hợp A: File .pt lưu dưới dạng Dict {layer_idx: [head_indices]}
                    if isinstance(data, dict):
                        return {
                            int(k): (list(v) if isinstance(v, (list, tuple, torch.Tensor)) else [int(v)])
                            for k, v in data.items()
                        }

                    # Trường hợp B: File .pt lưu dạng Ma trận Tensor 2D [num_layers, num_heads]
                    elif isinstance(data, torch.Tensor):
                        heads_dict: Dict[int, List[int]] = {}
                        if data.dim() == 2:
                            num_layers, num_heads = data.shape
                            flat_scores = data.view(-1)
                            # Lấy top 32 heads có điểm text-centric cao nhất
                            _, top_indices = torch.topk(flat_scores, k=min(top_k_heads, flat_scores.numel()))

                            for idx in top_indices.tolist():
                                l_idx = idx // num_heads
                                h_idx = idx % num_heads
                                if l_idx not in heads_dict:
                                    heads_dict[l_idx] = []
                                heads_dict[l_idx].append(h_idx)
                        return heads_dict

                # ─── 2. XỬ LÝ FILE .JSON ───
                elif p.suffix == ".json":
                    with open(p, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    return {int(k): list(v) for k, v in data.items()}

            else:
                _LOGGER.warning("File heads không tồn tại: %s, thử dùng fallback...", heads_json)

        if fallback:
            return {int(k): list(v) for k, v in fallback.items()}
        return {}

    def _patch_attention_layers(self) -> None:
        """Bọc (monkey-patch) hàm forward của các Self-Attention modules để lái Attention Weights trực tiếp."""
        controller = self

        for layer_idx, layer in enumerate(self.layers):
            attn_module = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
            if attn_module is None:
                continue

            orig_forward = attn_module.forward
            self._original_forwards[layer_idx] = orig_forward

            def make_patched_forward(l_idx: int, original_fn: object):
                def patched_forward(*args, **kwargs):
                    # Nếu controller đang OFF, chạy forward nguyên bản không can thiệp
                    if controller._mode == "off":
                        return original_fn(*args, **kwargs)

                    # Bật output_attentions=True để mô hình trả về ma trận attention weights
                    kwargs["output_attentions"] = True
                    outputs = original_fn(*args, **kwargs)

                    # Cấu trúc outputs chuẩn của HuggingFace Attention:
                    # (attn_output, attn_weights, present_key_value)
                    if isinstance(outputs, tuple) and len(outputs) >= 2 and outputs[1] is not None:
                        attn_output, attn_weights = outputs[0], outputs[1]
                        rest = outputs[2:]

                        # Thực hiện thuật toán Lái Attention (Steering)
                        steered_attn_weights = controller._steer_attention(
                            layer_idx=l_idx,
                            attn_weights=attn_weights,
                        )

                        outputs = (attn_output, steered_attn_weights) + rest

                    return outputs

                return patched_forward

            attn_module.forward = make_patched_forward(layer_idx, orig_forward)

    def _steer_attention(self, layer_idx: int, attn_weights: torch.Tensor) -> torch.Tensor:
        """Áp dụng thuật toán ASCD Steering lên ma trận Attention Weights.

        Args:
            layer_idx:    Chỉ số lớp Transformer hiện tại.
            attn_weights: Ma trận attention weights dạng Tensor [batch, num_heads, seq_len, kv_len].

        Returns:
            torch.Tensor ma trận attention weights đã qua xử lý steering.
        """
        steered_weights = attn_weights.clone()

        # ─── 1. POSITIVE STEERING (Nhánh Positive) ──────────────────────────────
        if self._mode == "positive":
            if layer_idx in self.text_heads:
                for head_idx in self.text_heads[layer_idx]:
                    if head_idx < steered_weights.shape[1]:
                        # Công thức: A_h = A_h + alpha_pos * |A_h|
                        steered_weights[:, head_idx, :, :] += self.alpha_pos * torch.abs(
                            steered_weights[:, head_idx, :, :]
                        )

        # ─── 2. NEGATIVE STEERING (Nhánh Negative) ──────────────────────────────
        elif self._mode == "negative":
            batch_size, num_heads, seq_len, kv_len = steered_weights.shape

            # Xác định phạm vi vị trí các tokens ảnh
            v_start = self.image_token_start_idx if self.image_token_start_idx is not None else 0
            v_end = self.image_token_end_idx if self.image_token_end_idx is not None else kv_len

            if v_start < v_end and v_start < kv_len:
                # Tính tổng điểm chú ý (attention score) được phân bổ cho từng token ảnh
                vis_attn_scores = steered_weights[:, :, :, v_start:v_end].sum(dim=(1, 2))  # [batch, vis_len]
                vis_len = v_end - v_start
                k_vis = max(1, int(vis_len * self.kappa_vis))

                # Lấy top k_vis visual tokens quan trọng nhất (V_crit)
                _, top_vis_indices = torch.topk(vis_attn_scores, k_vis, dim=-1)

                for b in range(batch_size):
                    crit_indices = top_vis_indices[b] + v_start
                    # Công thức: A_h(v) = A_h(v) - alpha_neg * |A_h(v)|
                    steered_weights[b, :, :, crit_indices] -= self.alpha_neg * torch.abs(
                        steered_weights[b, :, :, crit_indices]
                    )

        return steered_weights

    def activate_positive(self, img_start: Optional[int] = None, img_end: Optional[int] = None) -> None:
        """Kích hoạt trạng thái Positive Steering cho nhánh Positive.

        Args:
            img_start: Chỉ số bắt đầu vị trí token ảnh (nếu cần cập nhật).
            img_end:   Chỉ số kết thúc vị trí token ảnh (nếu cần cập nhật).
        """
        self._mode = "positive"
        if img_start is not None:
            self.image_token_start_idx = img_start
        if img_end is not None:
            self.image_token_end_idx = img_end

    def activate_negative(self, img_start: Optional[int] = None, img_end: Optional[int] = None) -> None:
        """Kích hoạt trạng thái Negative Steering cho nhánh Negative.

        Args:
            img_start: Chỉ số bắt đầu vị trí token ảnh (nếu cần cập nhật).
            img_end:   Chỉ số kết thúc vị trí token ảnh (nếu cần cập nhật).
        """
        self._mode = "negative"
        if img_start is not None:
            self.image_token_start_idx = img_start
        if img_end is not None:
            self.image_token_end_idx = img_end

    def deactivate(self) -> None:
        """Tắt Steering (Mô hình chạy forward pass bình thường)."""
        self._mode = "off"

    def remove_hooks(self) -> None:
        """Khôi phục hoàn toàn các hàm forward ban đầu của tất cả Attention Layers."""
        self.deactivate()
        for layer_idx, orig_forward in self._original_forwards.items():
            attn_module = getattr(self.layers[layer_idx], "self_attn", None) or getattr(self.layers[layer_idx], "attn", None)
            if attn_module is not None:
                attn_module.forward = orig_forward
        self._original_forwards.clear()