"""
Per-step VCD logit JSONL — implements VcdStepHook (ported from vcd-clean/vcd/logit_logger.py).

Usage:
    from extensions.logit_jsonl import LogitJsonlHook, StepWriterConfig

    cfg  = StepWriterConfig(topk=50)
    hook = LogitJsonlHook(path="outputs/steps.jsonl", cfg=cfg, tokenizer=tokenizer)
    hook.write_sample_start(question_id=123)
    model.generate(..., vcd_hooks=[hook])
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Union

import torch
from torch import nn

from vcd_core.hooks import VcdStepContext, VcdStepHook


@dataclass
class StepWriterConfig:
    """Configuration knobs for StepLogitWriter (excludes path/gt/tokenizer)."""
    topk: int = 100
    batch_idx: int = 0
    neg_topk_mode: str = "align_pos"


@dataclass
class _RawLogits:
    """The five raw logit tensors passed each decoding step."""
    pos: torch.Tensor
    neg: torch.Tensor
    contrastive: torch.Tensor
    cd_masked: torch.Tensor
    vcd: torch.Tensor


@dataclass
class _ComputedBranches:
    """Softmax probabilities + raw logits (batch-indexed) for all five branches."""
    full_pos: torch.Tensor
    full_neg: torch.Tensor
    full_cp: torch.Tensor
    full_pw: torch.Tensor
    full_vcd: torch.Tensor
    pos_logits: torch.Tensor
    neg_logits: torch.Tensor
    cp_logits: torch.Tensor
    pw_logits: torch.Tensor
    vcd_logits: torch.Tensor


class StepLogitWriter:
    """Append JSONL records for each VCD decoding step (5 logit branches)."""

    def __init__(
        self,
        path: str,
        cfg: Optional[StepWriterConfig] = None,
        gt_token_ids: Optional[List] = None,
        tokenizer: Any = None,
    ) -> None:
        cfg = cfg or StepWriterConfig()
        if cfg.neg_topk_mode not in {"align_pos", "independent"}:
            raise ValueError("neg_topk_mode must be one of: align_pos, independent")
        self.path = path
        self.topk = cfg.topk
        self.batch_idx = cfg.batch_idx
        self.neg_topk_mode = cfg.neg_topk_mode
        self.gt_token_ids: List = gt_token_ids or []
        self.tokenizer = tokenizer

    def write_sample_start(self, question_id: Union[int, str]) -> None:
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"sample_start": True, "question_id": int(question_id)},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def log_step(
        self,
        step_idx: int,
        next_tokens: torch.Tensor,
        raw: _RawLogits,
        cd_alpha: float,
        cd_beta: float,
    ) -> None:
        b = min(max(self.batch_idx, 0), raw.pos.size(0) - 1)
        k = min(self.topk, raw.pos.size(-1))

        with torch.no_grad():
            chosen_id = int(next_tokens[b].item())

            pos_vals, pos_ids = torch.topk(raw.pos[b], k=k)
            if self.neg_topk_mode == "independent":
                neg_vals, neg_ids = torch.topk(raw.neg[b], k=k)
            else:
                neg_ids = pos_ids
                neg_vals = raw.neg[b][pos_ids]
            cp_vals, cp_ids = torch.topk(raw.contrastive[b], k=k)
            pw_vals, pw_ids = torch.topk(raw.cd_masked[b], k=k)
            vcd_vals, vcd_ids = torch.topk(raw.vcd[b], k=k)

            computed = _ComputedBranches(
                full_pos=nn.functional.softmax(raw.pos[b], dim=-1),
                full_neg=nn.functional.softmax(raw.neg[b], dim=-1),
                full_cp=nn.functional.softmax(raw.contrastive[b], dim=-1),
                full_pw=nn.functional.softmax(raw.cd_masked[b], dim=-1),
                full_vcd=nn.functional.softmax(raw.vcd[b], dim=-1),
                pos_logits=raw.pos[b],
                neg_logits=raw.neg[b],
                cp_logits=raw.contrastive[b],
                pw_logits=raw.cd_masked[b],
                vcd_logits=raw.vcd[b],
            )

            rec = {
                "step": step_idx,
                "chosen_token_id": chosen_id,
                **self._maybe_decode_field("chosen_token_str", [chosen_id]),
                "chosen_token_logits": {
                    "pos": float(raw.pos[b, chosen_id].item()),
                    "neg": float(raw.neg[b, chosen_id].item()),
                    "contrastive_pre_apc": float(raw.contrastive[b, chosen_id].item()),
                    "cd_after_apc_pre_warp": float(raw.cd_masked[b, chosen_id].item()),
                    "vcd": float(raw.vcd[b, chosen_id].item()),
                },
                "chosen_token_probs": {
                    "pos": float(computed.full_pos[chosen_id].item()),
                    "neg": float(computed.full_neg[chosen_id].item()),
                    "contrastive_pre_apc": float(computed.full_cp[chosen_id].item()),
                    "vcd_pre_warp": float(computed.full_pw[chosen_id].item()),
                    "vcd": float(computed.full_vcd[chosen_id].item()),
                },
                "cd_alpha": float(cd_alpha),
                "cd_beta": float(cd_beta),
                "neg_topk_mode": self.neg_topk_mode,
                "entropy": {
                    "pos": self._entropy(computed.full_pos),
                    "neg": self._entropy(computed.full_neg),
                    "contrastive_pre_apc": self._entropy(computed.full_cp),
                    "cd_after_apc_pre_warp": self._entropy(computed.full_pw),
                    "vcd": self._entropy(computed.full_vcd),
                },
                "pos_top5_logits": self._top5(pos_vals),
                "neg_top5_logits": self._top5(neg_vals),
                "contrastive_pre_apc_top5_logits": self._top5(cp_vals),
                "vcd_top5_logits": self._top5(vcd_vals),
                "pos_topk": self._topk_entry(pos_ids, pos_vals, computed.full_pos),
                "neg_topk": self._topk_entry(neg_ids, neg_vals, computed.full_neg),
                "contrastive_pre_apc_topk": self._topk_entry(cp_ids, cp_vals, computed.full_cp),
                "cd_after_apc_pre_warp_topk": self._topk_entry(pw_ids, pw_vals, computed.full_pw),
                "vcd_topk": self._topk_entry(vcd_ids, vcd_vals, computed.full_vcd),
                "gt_step_probs": self._gt_probs(computed),
            }

        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def _entropy(probs: torch.Tensor) -> float:
        p = probs.clamp(min=1e-40)
        return float(-(p * p.log()).sum().item())

    @staticmethod
    def _top5(sorted_topk_vals: torch.Tensor) -> list:
        lst = sorted_topk_vals.detach().cpu().tolist()
        return [float(lst[i]) if i < len(lst) else None for i in range(5)]

    def _topk_entry(
        self,
        ids: torch.Tensor,
        logits: torch.Tensor,
        full_probs: torch.Tensor,
    ) -> dict:
        probs = full_probs[ids]
        entry: dict = {
            "token_ids": ids.detach().cpu().tolist(),
            "logits": logits.detach().cpu().tolist(),
            "probs": probs.detach().cpu().tolist(),
        }
        if self.tokenizer is not None:
            entry["token_strs"] = self._decode_ids(ids.detach().cpu().tolist())
        return entry

    def _gt_probs(self, computed: _ComputedBranches) -> list:
        out = []
        for entry in self.gt_token_ids:
            tid, word = (
                (entry[0], entry[1]) if isinstance(entry, (list, tuple)) else (entry, "")
            )
            tid = int(tid)
            if not (0 <= tid < computed.full_pos.size(0)):
                continue
            row: dict = {
                "token_id": tid,
                "word": word,
                "pos": float(computed.full_pos[tid].item()),
                "neg": float(computed.full_neg[tid].item()),
                "contrastive_pre_apc": float(computed.full_cp[tid].item()),
                "vcd_pre_warp": float(computed.full_pw[tid].item()),
                "vcd": float(computed.full_vcd[tid].item()),
                "pos_logit": float(computed.pos_logits[tid].item()),
                "neg_logit": float(computed.neg_logits[tid].item()),
                "contrastive_pre_apc_logit": float(computed.cp_logits[tid].item()),
                "cd_after_apc_pre_warp_logit": float(computed.pw_logits[tid].item()),
                "vcd_logit": float(computed.vcd_logits[tid].item()),
            }
            if self.tokenizer is not None:
                row["token_str"] = self._decode_ids([tid])[0]
            out.append(row)
        return out

    def _decode_ids(self, token_ids: list) -> list:
        out = []
        for tid in token_ids:
            try:
                s = self.tokenizer.decode(
                    [tid],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            except Exception:
                s = f"<id:{tid}>"
            out.append(s)
        return out

    def _maybe_decode_field(self, key: str, token_ids: list) -> dict:
        if self.tokenizer is None:
            return {}
        decoded = self._decode_ids(token_ids)
        return {key: decoded[0] if len(decoded) == 1 else decoded}


class LogitJsonlHook(StepLogitWriter):
    """VcdStepHook that writes StepLogitWriter records each decoding step."""

    def on_step(self, ctx: VcdStepContext) -> None:
        self.log_step(
            step_idx=ctx.step,
            next_tokens=ctx.next_tokens,
            raw=_RawLogits(
                pos=ctx.pos_logits,
                neg=ctx.neg_logits,
                contrastive=ctx.contrastive_logits,
                cd_masked=ctx.cd_logits_after_apc,
                vcd=ctx.vcd_logits,
            ),
            cd_alpha=ctx.cd_alpha,
            cd_beta=ctx.cd_beta,
        )


def is_logit_jsonl_hook(hook: object) -> bool:
    return isinstance(hook, LogitJsonlHook)
