"""Helpers for LLaVA 1.5 VCD integration."""

from __future__ import annotations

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


__all__ = ["patch_llava_prepare_inputs_for_generation_cd"]
