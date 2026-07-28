"""Optional per-step callbacks for VCD sampling (logging, analysis, etc.)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class VcdStepContext:
    """One decoding step inside contrastive sampling."""

    step: int
    pos_logits: torch.Tensor
    neg_logits: torch.Tensor
    contrastive_logits: torch.Tensor
    cd_logits_after_apc: torch.Tensor
    vcd_logits: torch.Tensor
    next_tokens: torch.Tensor
    cd_alpha: float
    cd_beta: float


@runtime_checkable
class VcdStepHook(Protocol):
    """Called once per generated token when VCD (images_cd) is active."""

    def on_step(self, ctx: VcdStepContext) -> None:
        ...
