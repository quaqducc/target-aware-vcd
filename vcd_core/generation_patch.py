"""Allow VCD-specific kwargs through transformers generate() validation."""

from __future__ import annotations

import transformers.generation.utils as _gen_utils

_VCD_EXTRA_KWARGS = frozenset(
    {
        "images_cd",
        "cd_alpha",
        "cd_beta",
        "vcd_hooks",
        "alpha_controller",
        "icd_state",
        "maskcd_controller",
        "tavcd_controller",
        "sid_emb",
        "sid_module",
    }
)

_orig_validate = _gen_utils.GenerationMixin._validate_model_kwargs


def _vcd_validate_model_kwargs(self, model_kwargs: dict) -> None:
    saved = {k: model_kwargs.pop(k) for k in _VCD_EXTRA_KWARGS if k in model_kwargs}
    _orig_validate(self, model_kwargs)
    model_kwargs.update(saved)


def patch_validate_model_kwargs() -> None:
    """Call once after evolve_vcd_sampling() so generate() accepts VCD kwargs."""
    _gen_utils.GenerationMixin._validate_model_kwargs = _vcd_validate_model_kwargs
