"""
MaskCD — Image Head Masked Contrastive Decoding.

Bài báo: "MaskCD: Mitigating Object Hallucinations via Image Head Masking"
         (EMNLP Findings 2025, arXiv 2510.02790)

Cách hoạt động:
  1. Offline: xác định attention heads trong LLM backbone tập trung nhiều nhất
     vào image tokens ("image heads"). Lưu vào file JSON.
  2. Inference: chạy HAI forward pass mỗi bước decode:
       - Positive: forward pass bình thường với full attention.
       - Negative: cùng input, nhưng phần đóng góp của image heads vào output
         projection bị zeroed out qua forward-pre-hook.
     Contrastive logits: pos + alpha * (pos - neg)

Hỗ trợ 2 kiến trúc:
  - Qwen-VL:  model.transformer.h[i].attn.c_proj
  - LLaVA-1.5: model.language_model.model.layers[i].self_attn.o_proj

Cách dùng:
    # 1) Profile một lần (xem scripts/profile_llava_image_heads.py)
    # 2) Lúc inference:
    ctrl = MaskCDController(model, heads_json="maskcd_heads/llava_image_heads.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch

_LOGGER = logging.getLogger(__name__)

def _get_output_proj(model: torch.nn.Module, layer_idx: int) -> torch.nn.Module:
    """Trả về output projection module của attention layer, hỗ trợ Qwen và LLaVA."""
    # Qwen-VL
    try:
        return model.transformer.h[layer_idx].attn.c_proj
    except AttributeError:
        pass
    # LLaVA-1.5: transformers >= 4.37 — language_model là attribute trực tiếp
    try:
        return model.language_model.model.layers[layer_idx].self_attn.o_proj
    except AttributeError:
        pass
    # LLaVA-1.5: transformers cũ hơn
    try:
        return model.model.language_model.model.layers[layer_idx].self_attn.o_proj
    except AttributeError:
        pass
    raise RuntimeError(
        f"MaskCDController: cannot find output projection at layer {layer_idx}. "
        "Model architecture not supported (expected Qwen-VL or LLaVA-1.5)."
    )


def _get_num_heads_hidden(model) -> tuple[int, int]:
    """Trả về (num_attention_heads, hidden_size) từ config."""
    cfg = getattr(model, "config", None)
    # LLaVA bọc config trong text_config
    text_cfg = getattr(cfg, "text_config", cfg)
    num_heads = getattr(text_cfg, "num_attention_heads", None) or cfg.num_attention_heads
    hidden = getattr(text_cfg, "hidden_size", None) or cfg.hidden_size
    return int(num_heads), int(hidden)


class MaskCDController:
    """Quản lý output-proj pre-hooks để zeroing image head cho Qwen-VL và LLaVA-1.5.

    Args:
        model: QWenLMHeadModel hoặc LlavaForConditionalGeneration đã load.
        heads_json: Đường dẫn JSON do profile script tạo ra.
                    Định dạng: {"layer_idx": [head_idx, ...], ...}
        fallback_heads: Dùng khi heads_json là None hoặc file không tồn tại.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        heads_json: Optional[str] = None,
        fallback_heads: Optional[Dict[int, List[int]]] = None,
    ) -> None:
        self._hooks: list = []
        self._active = False

        image_heads = self._load_heads(heads_json, fallback_heads)
        if not image_heads:
            raise ValueError(
                "MaskCDController: no image heads found. "
                "Run profile script first, then pass heads_json='path/to/image_heads.json'"
            )

        num_heads, hidden_size = _get_num_heads_hidden(model)
        head_dim: int = hidden_size // num_heads

        for layer_str, heads in image_heads.items():
            layer_idx = int(layer_str)
            proj = _get_output_proj(model, layer_idx)
            hook = proj.register_forward_pre_hook(
                self._make_hook(heads, head_dim)
            )
            self._hooks.append(hook)

        self._num_layers_hooked = len(image_heads)
        _LOGGER.info(
            "MaskCD hooks registered: layers=%d  total_heads=%d  head_dim=%d",
            self._num_layers_hooked,
            sum(len(v) for v in image_heads.values()),
            head_dim,
        )

    def _make_hook(self, heads: List[int], head_dim: int) -> object:
        _heads = list(heads)
        _head_dim = int(head_dim)

        def hook_fn(module: torch.nn.Module, input_tuple: tuple) -> Optional[tuple]:
            if not self._active:
                return None
            hidden = input_tuple[0].clone()
            for h in _heads:
                start = h * _head_dim
                end = start + _head_dim
                hidden[:, :, start:end] = 0.0
            return (hidden,)

        return hook_fn

    def activate(self) -> None:
        self._active = True

    def deactivate(self) -> None:
        self._active = False

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @staticmethod
    def _load_heads(
        heads_json: Optional[str],
        fallback: Optional[Dict[int, List[int]]],
    ) -> Dict[str, List[int]]:
        if heads_json is not None:
            p = Path(heads_json)
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return {str(k): list(v) for k, v in data.items()}
            else:
                _LOGGER.warning("heads_json not found, trying fallback: %s", heads_json)

        if fallback:
            return {str(k): list(v) for k, v in fallback.items()}

        return {}
