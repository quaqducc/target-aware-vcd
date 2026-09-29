"""Helpers for LLaVA 1.5 VCD integration."""

from __future__ import annotations

import functools
from typing import Any


def patch_llava_prepare_inputs_for_generation_cd(model_cls: type) -> None:
    """Patch `prepare_inputs_for_generation_cd` for VCD neg branch on LLaVA models.

    The negative branch should use the noisy image tensor (`images_cd`) only at the
    first decoding step while pixel values are still provided.
    """

    def _prepare_inputs_for_generation_cd(self: Any, input_ids, **kwargs):
        inputs = self.prepare_inputs_for_generation(input_ids, **kwargs)
        if inputs.get("pixel_values") is not None and kwargs.get("images_cd") is not None:
            inputs["pixel_values"] = kwargs["images_cd"]
        return inputs

    model_cls.prepare_inputs_for_generation_cd = _prepare_inputs_for_generation_cd


def patch_llava_drop_pixel_after_prefill(model_cls: type) -> None:
    """Fix VCD loop compatibility with transformers 5.x incremental generation.

    Transformers 5.x generate() passes next_sequence_length=1 and cache_position=[N]
    directly to prepare_inputs_for_generation so each decode step processes exactly one
    new token. VCD's monkey-patched sample() loop does NOT pass these arguments, so the
    base class receives next_sequence_length=None and no cache_position. Without these:
      - input_ids is not trimmed → full sequence re-processed at every step
      - LLaMA adds ALL token K,V pairs to the cache each step (not just the new one)
      - Cache grows by ~596 entries/step (not 1) → OOM after ~27 steps

    pixel_values is handled correctly by the base class MULTIMODAL_INPUTS_TO_DROP_OUTSIDE_PREFILL
    mechanism (is_first_iteration defaults to False when not passed) — no extra action needed
    for pixel dropping since VCD's sample.py already sets model_kwargs["is_first_iteration"]=False.
    """
    import torch as _torch

    orig = model_cls.prepare_inputs_for_generation

    @functools.wraps(orig)
    def _patched(self, input_ids, next_sequence_length=None, **kwargs):
        pv = kwargs.get("past_key_values")
        past_len = 0
        if pv is not None:
            try:
                past_len = pv.get_seq_length()
            except AttributeError:
                try:
                    past_len = pv[0][0].shape[2]
                except Exception:
                    past_len = 0

        if past_len == 0:
            # Prefill step: pixel_values must reach the model for image encoding.
            # The base class defaults is_first_iteration=False which would drop
            # pixel_values via MULTIMODAL_INPUTS_TO_DROP_OUTSIDE_PREFILL. Force True.
            kwargs.setdefault("is_first_iteration", True)
            # transformers 4.45+ pre-initializes past_key_values=DynamicCache() before
            # calling _sample, so past_key_values is not None on the prefill step.
            # LLaMA's prepare_inputs_for_generation then checks cache_position.shape[0]
            # even on the first call — crash if cache_position is None (the default).
            if kwargs.get("cache_position") is None:
                kwargs["cache_position"] = _torch.arange(
                    input_ids.shape[-1], device=input_ids.device, dtype=_torch.long
                )
        else:
            # Decode step: process only the 1 new token (not the full growing sequence).
            # Without next_sequence_length=1, the base class does no trimming and the
            # model recomputes ALL positions, growing the KV cache by len(input_ids)
            # instead of by 1 per step.
            next_sequence_length = 1
            # cache_position tells LLaMA which absolute position to compute K,V for.
            if kwargs.get("cache_position") is None:
                kwargs["cache_position"] = _torch.tensor(
                    [past_len], device=input_ids.device, dtype=_torch.long
                )

        return orig(self, input_ids, next_sequence_length=next_sequence_length, **kwargs)

    model_cls.prepare_inputs_for_generation = _patched


__all__ = [
    "patch_llava_prepare_inputs_for_generation_cd",
    "patch_llava_drop_pixel_after_prefill",
]
