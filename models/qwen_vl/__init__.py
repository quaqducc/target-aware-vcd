"""Qwen-VL-Chat fork for VCD inference (from vcd-clean / Qwen-VL origin).

Heavy deps (torch, transformers) load only when accessing QWenLMHeadModel:

  from models.qwen_vl import QWenLMHeadModel
  from models.qwen_vl.modeling_qwen import QWenLMHeadModel
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from models.qwen_vl.modeling_qwen import QWenLMHeadModel as QWenLMHeadModel

__all__ = ["QWenLMHeadModel"]


def __getattr__(name: str):
    if name == "QWenLMHeadModel":
        from models.qwen_vl.modeling_qwen import QWenLMHeadModel

        return QWenLMHeadModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
