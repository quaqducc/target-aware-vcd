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
        "ascd_controller",
        "use_cd",
        "cd_method",
    }
)

_orig_validate = getattr(_gen_utils.GenerationMixin, "_validate_model_kwargs", None)

# 2. Định nghĩa hàm validate tạm thời pop tham số custom rồi dán lại
def _vcd_validate_model_kwargs(self, model_kwargs: dict) -> None:
    saved = {k: model_kwargs.pop(k) for k in _VCD_EXTRA_KWARGS if k in model_kwargs}
    if _orig_validate is not None:
        _orig_validate(self, model_kwargs)
    model_kwargs.update(saved)


def patch_validate_model_kwargs() -> None:
    """Call once after evolve_vcd_sampling() so generate() accepts VCD kwargs."""
    if getattr(_gen_utils.GenerationMixin, "_validate_model_kwargs", None) != _vcd_validate_model_kwargs:
        _gen_utils.GenerationMixin._validate_model_kwargs = _vcd_validate_model_kwargs
    _gen_utils.GenerationMixin._validate_model_kwargs = _vcd_validate_model_kwargs
