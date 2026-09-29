"""
vcd_core — minimal Visual Contrastive Decoding (ported from vcd_origin).

Usage:
    from vcd_core import evolve_vcd_sampling, add_diffusion_noise
    from vcd_core.hooks import VcdStepContext, VcdStepHook

    evolve_vcd_sampling()
    noisy = add_diffusion_noise(image_tensor, noise_step=500)
    model.generate(..., images_cd=noisy, cd_alpha=0.5, cd_beta=0.1, vcd_hooks=[...])
"""

# Heavy model-serving imports require compatible transformers/tokenizers.
# Guard them so data-pipeline scripts (which only need sampling_utils) can
# import vcd_core without pulling in the full transformers stack.
try:
    from vcd_core.generation_patch import patch_validate_model_kwargs
    from vcd_core.hooks import VcdStepContext, VcdStepHook
    from vcd_core.noise import add_diffusion_noise
    from vcd_core.decode_utils import is_degenerate_caption, sanitize_caption, strip_instruction_echo
    from vcd_core.sample import evolve_vcd_sampling, set_min_new_tokens
except (ImportError, Exception):
    pass
from vcd_core.sampling_utils import get_min_new_tokens

__all__ = [
    "add_diffusion_noise",
    "evolve_vcd_sampling",
    "patch_validate_model_kwargs",
    "set_min_new_tokens",
    "get_min_new_tokens",
    "sanitize_caption",
    "strip_instruction_echo",
    "is_degenerate_caption",
    "VcdStepContext",
    "VcdStepHook",
]
