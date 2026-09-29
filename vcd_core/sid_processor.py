"""SIDLogitsProcessor — Self-Introspective Decoding cho Qwen2-VL.

Paper: "Self-Introspective Decoding: Alleviating Hallucinations for Large
Vision-Language Models" (ICLR 2025)  https://arxiv.org/abs/2408.02032

CT²S approximation:
  Vision token importance ≈ L2 norm of their merged embeddings.
  Top-suppress_ratio most important tokens are zeroed out to amplify
  hallucination in the negative branch.  Contrastive decoding then
  suppresses those hallucinations in the final output.

Tương thích với transformers >= 4.45 (Qwen2VLModel mới có cấu trúc
model.model.language_model thay vì model.model.layers trực tiếp).
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import torch
from transformers.generation.logits_process import LogitsProcessor

log = logging.getLogger(__name__)

_QWEN2VL_IMAGE_PAD_ID = 151655


def _find_text_model(model: torch.nn.Module) -> Optional[torch.nn.Module]:
    """Tìm text transformer module trong Qwen2-VL (hỗ trợ nhiều transformers version).

    - Cấu trúc mới (transformers >= ~4.47): model.model.language_model
    - Cấu trúc cũ: model.model (có layers trực tiếp)
    """
    # New structure: Qwen2VLModel → language_model
    try:
        lm = model.model.language_model
        if lm is not None:
            return lm
    except AttributeError:
        pass

    # Old structure: Qwen2VLModel có layers trực tiếp
    try:
        mm = model.model
        if hasattr(mm, 'layers'):
            return mm
    except AttributeError:
        pass

    return None


def _capture_merged_embeds(
    model: torch.nn.Module,
    pos_inputs: dict,
) -> Optional[torch.Tensor]:
    """Chạy 1 forward pass để bắt merged vision+text embeddings.

    Hook trên text_model (language_model hoặc model.model) để bắt
    inputs_embeds kwarg — đây là merged tensor sau khi visual tokens
    đã được ghép vào text embeddings.

    Returns:
        Tensor (1, seq_len, hidden_dim) hoặc None nếu thất bại.
    """
    text_model = _find_text_model(model)
    if text_model is None:
        log.warning("SID: không tìm thấy text transformer module — bỏ qua SID")
        return None

    captured: dict = {}

    def _kwarg_hook(module, args, kwargs):
        emb = kwargs.get("inputs_embeds")
        if emb is not None and "embeds" not in captured:
            captured["embeds"] = emb.detach().clone()

    handle = None
    try:
        handle = text_model.register_forward_pre_hook(_kwarg_hook, with_kwargs=True)
    except TypeError:
        # PyTorch < 2.0 không hỗ trợ with_kwargs — fallback sang args hook
        def _args_hook(module, args):
            if args and isinstance(args[0], torch.Tensor) and "embeds" not in captured:
                captured["embeds"] = args[0].detach().clone()
        handle = text_model.register_forward_pre_hook(_args_hook)
    except Exception as e:
        log.warning("SID: không đăng ký được capture hook: %s", e)
        return None

    try:
        with torch.no_grad():
            model(**pos_inputs, use_cache=False)
    except Exception as e:
        log.warning("SID: capture forward pass thất bại: %s", e)
        return None
    finally:
        if handle is not None:
            handle.remove()

    embeds = captured.get("embeds")
    if embeds is None:
        log.warning("SID: hook không bắt được inputs_embeds — bỏ qua SID")
    return embeds


def compute_sid_neg_embeds(
    merged_embeds: torch.Tensor,
    vision_positions: torch.Tensor,
    suppress_ratio: float = 0.5,
) -> torch.Tensor:
    """Tạo negative embeddings bằng cách zero hóa vision tokens quan trọng nhất.

    Args:
        merged_embeds: (1, seq_len, hidden_dim)
        vision_positions: 1D tensor các vị trí vision tokens trong sequence
        suppress_ratio: tỷ lệ tokens bị suppress (0.5 = top-50%)

    Returns:
        neg_embeds (1, seq_len, hidden_dim)
    """
    if len(vision_positions) == 0:
        return merged_embeds.clone()

    vision_embs = merged_embeds[0, vision_positions, :]  # (n_vis, hidden)
    importance = vision_embs.norm(dim=-1)                 # L2 norm

    n_suppress = max(1, int(len(vision_positions) * suppress_ratio))
    suppress_local_idx = importance.topk(n_suppress).indices
    suppress_pos = vision_positions[suppress_local_idx]

    neg = merged_embeds.clone()
    neg[0, suppress_pos, :] = 0.0
    return neg


class SIDLogitsProcessor(LogitsProcessor):
    """Self-Introspective Decoding logits processor cho Qwen2-VL.

    Usage:
        sid_proc = SIDLogitsProcessor(model, pos_inputs)
        output_ids = model.generate(**pos_inputs, logits_processor=[sid_proc])
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pos_inputs: dict,
        suppress_ratio: float = 0.5,
        cd_alpha: float = 0.5,
        cd_beta: float = 0.1,
        image_pad_token_id: int = _QWEN2VL_IMAGE_PAD_ID,
    ) -> None:
        self.model = model
        self.pos_inputs = pos_inputs
        self.suppress_ratio = suppress_ratio
        self.cd_alpha = cd_alpha
        self.cd_beta = cd_beta
        self._image_pad_id = image_pad_token_id

        self._neg_past_kv = None
        self._step = 0
        self._skip = False
        self._neg_embeds: Optional[torch.Tensor] = None

        # Locate text model and lm_head for direct calls
        self._text_model = _find_text_model(model)
        self._lm_head = getattr(model, "lm_head", None)
        if self._text_model is None or self._lm_head is None:
            log.warning("SID: không tìm thấy text_model hoặc lm_head — passthrough")
            self._skip = True
            return

        # Capture merged embeddings via hook
        merged = _capture_merged_embeds(model, pos_inputs)
        if merged is None:
            log.warning("SID: capture thất bại — chạy ở chế độ passthrough")
            self._skip = True
            return

        input_ids = pos_inputs["input_ids"]
        vision_pos = (input_ids[0] == image_pad_token_id).nonzero(as_tuple=True)[0]

        if len(vision_pos) == 0:
            log.warning("SID: không tìm thấy image_pad tokens — passthrough")
            self._skip = True
            return

        log.info(
            "SID: %d vision tokens, suppressing top-%.0f%% (n=%d)",
            len(vision_pos),
            suppress_ratio * 100,
            max(1, int(len(vision_pos) * suppress_ratio)),
        )
        self._neg_embeds = compute_sid_neg_embeds(merged, vision_pos, suppress_ratio)

    @torch.no_grad()
    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        if self._skip or self._neg_embeds is None:
            return scores

        if self._neg_past_kv is None:
            # Bước 0: prefill neg branch với suppressed embeddings
            neg_out = self._text_model(
                inputs_embeds=self._neg_embeds,
                attention_mask=self.pos_inputs.get("attention_mask"),
                use_cache=True,
            )
            neg_logits = self._lm_head(
                neg_out.last_hidden_state[:, -1:, :]
            ).squeeze(1).float()
            self._neg_past_kv = neg_out.past_key_values

        else:
            # Bước 1+: chỉ forward token cuối với KV cache
            neg_out = self._text_model(
                input_ids=input_ids[:, -1:],
                past_key_values=self._neg_past_kv,
                use_cache=True,
            )
            self._neg_past_kv = neg_out.past_key_values
            neg_logits = self._lm_head(
                neg_out.last_hidden_state[:, -1:, :]
            ).squeeze(1).float()

        # APC cutoff + contrastive: (1+α)*pos - α*neg
        cutoff = math.log(self.cd_beta) + scores.max(dim=-1, keepdim=True).values
        cd = (1.0 + self.cd_alpha) * scores - self.cd_alpha * neg_logits
        cd = torch.where(scores >= cutoff, cd, torch.full_like(cd, -float("inf")))

        self._step += 1
        return cd
