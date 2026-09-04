"""
Monkey-patched GenerationMixin.sample() for Visual Contrastive Decoding.

Ported from vcd_origin/VCD/vcd_utils/vcd_sample.py with two additions:
  - optional vcd_hooks (see hooks.py) for JSONL logging etc.
  - pops vcd_hooks from model_kwargs so transformers validation stays clean

VCD formula (same as origin):
  contrastive = (1 + alpha) * pos - alpha * neg
              = pos + alpha * (pos - neg)
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Union

import torch
import torch.distributed as dist
from torch import nn

import transformers
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
    validate_stopping_criteria,
)
try:
    # transformers<=4.44 style
    from transformers.generation.utils import (
        SampleDecoderOnlyOutput,
        SampleEncoderDecoderOutput,
    )
except ImportError:  # pragma: no cover - compatibility with newer transformers
    # transformers>=4.45 style
    from transformers.generation.utils import (
        GenerateDecoderOnlyOutput as SampleDecoderOnlyOutput,
        GenerateEncoderDecoderOutput as SampleEncoderDecoderOutput,
    )

from vcd_core.hooks import VcdStepContext, VcdStepHook
from vcd_core.sampling_utils import (
    apply_min_new_tokens_mask,
    get_min_new_tokens,
    sample_next_tokens,
    set_min_new_tokens,
    token_ids_to_block_early_stop,
)


def _pop_vcd_hooks(model_kwargs: dict) -> List[VcdStepHook]:
    raw = model_kwargs.pop("vcd_hooks", None)
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    return list(raw)


def _pop_alpha_controller(model_kwargs: dict) -> Optional[object]:
    return model_kwargs.pop("alpha_controller", None)


def _pop_maskcd_controller(model_kwargs: dict) -> Optional[object]:
    return model_kwargs.pop("maskcd_controller", None)


def _pop_icd_state(model_kwargs: dict) -> Optional[object]:
    return model_kwargs.pop("icd_state", None)

def _pop_ascd_controller(model_kwargs: dict):
    return model_kwargs.pop("ascd_controller", None)

def _notify_hooks(
    hooks: List[VcdStepHook],
    *,
    step: int,
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    contrastive_logits: torch.Tensor,
    cd_logits_after_apc: torch.Tensor,
    vcd_logits: torch.Tensor,
    next_tokens: torch.Tensor,
    cd_alpha: float,
    cd_beta: float,
) -> None:
    if not hooks:
        return
    ctx = VcdStepContext(
        step=step,
        pos_logits=pos_logits,
        neg_logits=neg_logits,
        contrastive_logits=contrastive_logits,
        cd_logits_after_apc=cd_logits_after_apc,
        vcd_logits=vcd_logits,
        next_tokens=next_tokens,
        cd_alpha=cd_alpha,
        cd_beta=cd_beta,
    )
    for hook in hooks:
        hook.on_step(ctx)


def sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    logits_warper: Optional[LogitsProcessorList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer=None,
    **model_kwargs,
) -> Union[SampleDecoderOnlyOutput, SampleEncoderDecoderOutput, torch.LongTensor]:
    logits_processor = logits_processor or LogitsProcessorList()
    stopping_criteria = stopping_criteria or StoppingCriteriaList()

    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList(MaxLengthCriteria(max_length=max_length))` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)

    logits_warper = logits_warper or LogitsProcessorList()
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = (
        torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None
    )
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    encoder_attentions = None
    encoder_hidden_states = None
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
    this_peer_finished = False

    vcd_hooks = _pop_vcd_hooks(model_kwargs)
    alpha_controller = _pop_alpha_controller(model_kwargs)
    maskcd_controller = _pop_maskcd_controller(model_kwargs)
    icd_state = _pop_icd_state(model_kwargs)
    ascd_controller = _pop_ascd_controller(model_kwargs)
    # HF _update_model_kwargs_for_generation drops unknown keys — keep VCD scalars.
    vcd_static = {
        k: model_kwargs[k]
        for k in ("cd_alpha", "cd_beta")
        if k in model_kwargs
    }
    images_cd = model_kwargs.get("images_cd")
    model_kwargs_cd = model_kwargs.copy()
    model_kwargs_maskcd = model_kwargs.copy() if maskcd_controller is not None else None
    _use_cd = images_cd is not None or maskcd_controller is not None or icd_state is not None or ascd_controller is not None
    vcd_step = 0

    _initial_len = input_ids.shape[-1]
    _min_new_tokens = get_min_new_tokens()
    _blocked_stop_ids = token_ids_to_block_early_stop(eos_token_id, pad_token_id)

    while True:
        # 1. Chuẩn bị model_inputs cho mỗi bước sinh token mới
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        if synced_gpus:
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            if this_peer_finished_flag.item() == 0.0:
                break

        # 2. Kích hoạt ASCD positive branch (đặt ở cấp vòng lặp để chạy được cả 1 GPU)
        if ascd_controller is not None:
            ascd_controller.activate_positive()

        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        # 4. Tắt ASCD positive branch 
        if ascd_controller is not None:
            ascd_controller.deactivate()
                
        if synced_gpus and this_peer_finished:  
            continue

        next_token_logits = outputs.logits[:, -1, :]

        output_attentions_wo_img = (
            output_attentions if output_attentions is not None else self.generation_config.output_attentions
        )
        output_hidden_states_wo_img = (
            output_hidden_states
            if output_hidden_states is not None
            else self.generation_config.output_hidden_states
        )

        _neg_outputs = None
        if _use_cd:
            # ── Negative branch (method-specific) ─────────────────────────────
            if images_cd is not None:
                # Standard VCD: diffusion-noisy image branch
                model_inputs_cd = self.prepare_inputs_for_generation_cd(input_ids, **model_kwargs_cd)
                _neg_outputs = self(
                    **model_inputs_cd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
            elif maskcd_controller is not None:
                # MaskCD: same image, image-attention heads zeroed via hooks
                model_inputs_maskcd = self.prepare_inputs_for_generation(input_ids, **model_kwargs_maskcd)
                maskcd_controller.activate()
                _neg_outputs = self(
                    **model_inputs_maskcd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                maskcd_controller.deactivate()

            elif ascd_controller is not None:
                # ASCD: same image, same prompt, but positive branch is activated
                model_inputs_ascd = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                ascd_controller.activate_negative()
                _neg_outputs = self(**model_inputs_ascd, return_dict=True)
                ascd_controller.deactivate()
            
            else:
                # ICD: distorted-instruction branch (same image, different prompt)
                model_inputs_icd = self.prepare_inputs_for_generation(
                    icd_state.input_ids_icd,
                    **{**icd_state.model_kwargs_icd,
                       "attention_mask": icd_state.attention_mask_icd},
                )
                _neg_outputs = self(
                    **model_inputs_icd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )

            next_token_logits_cd = _neg_outputs.logits[:, -1, :]

            cd_alpha = model_kwargs.get("cd_alpha")
            cd_alpha = 0.5 if cd_alpha is None else float(cd_alpha)
            cd_beta = model_kwargs.get("cd_beta")
            cd_beta = 0.1 if cd_beta is None else float(cd_beta)

            if alpha_controller is not None:
                cd_alpha = float(
                    alpha_controller.get_alpha(
                        vcd_step,
                        next_token_logits,
                        next_token_logits_cd,
                    )
                )
                _runtime = getattr(alpha_controller, "model", None)
                _gate = getattr(_runtime, "_last_gate", None)
                _mag  = getattr(_runtime, "_last_mag",  None)
                if _gate is not None:
                    print(f"  step={vcd_step:3d}  gate={int(_gate >= 0.5)}  mag={_mag:.4f}  alpha={cd_alpha:.4f}")
                else:
                    print(f"  step={vcd_step:3d}  alpha={cd_alpha:.4f}")

            cutoff = torch.log(torch.tensor(cd_beta, device=next_token_logits.device)) + next_token_logits.max(
                dim=-1, keepdim=True
            ).values

            if icd_state is not None:
                # ICD: subtraction formula  pos - α·neg_distorted
                contrastive_logits = next_token_logits - cd_alpha * next_token_logits_cd
            else:
                # VCD / MaskCD: standard formula  (1+α)·pos - α·neg
                contrastive_logits = (1 + cd_alpha) * next_token_logits - cd_alpha * next_token_logits_cd

            cd_logits_after_apc = contrastive_logits.masked_fill(
                next_token_logits < cutoff, -float("inf")
            )

            next_token_scores = logits_processor(input_ids, cd_logits_after_apc)
            next_token_scores = logits_warper(input_ids, next_token_scores)
            next_token_scores = apply_min_new_tokens_mask(
                next_token_scores,
                generated_len=input_ids.shape[-1],
                initial_len=_initial_len,
                min_new_tokens=_min_new_tokens,
                blocked_token_ids=_blocked_stop_ids,
            )

            pos_scores = logits_processor(input_ids, next_token_logits)
            pos_scores = logits_warper(input_ids, pos_scores)
            pos_scores = apply_min_new_tokens_mask(
                pos_scores,
                generated_len=input_ids.shape[-1],
                initial_len=_initial_len,
                min_new_tokens=_min_new_tokens,
                blocked_token_ids=_blocked_stop_ids,
            )
            next_tokens = sample_next_tokens(
                next_token_scores,
                fallback_scores=pos_scores,
            )

            if alpha_controller is not None:
                alpha_controller.commit_step_features(
                    next_token_logits,
                    next_token_logits_cd,
                    int(next_tokens[0].item()),
                )

            _notify_hooks(
                vcd_hooks,
                step=vcd_step,
                pos_logits=next_token_logits,
                neg_logits=next_token_logits_cd,
                contrastive_logits=contrastive_logits,
                cd_logits_after_apc=cd_logits_after_apc,
                vcd_logits=next_token_scores,
                next_tokens=next_tokens,
                cd_alpha=cd_alpha,
                cd_beta=cd_beta,
            )
            vcd_step += 1
        else:
            next_token_scores = logits_processor(input_ids, next_token_logits)
            next_token_scores = logits_warper(input_ids, next_token_scores)
            next_token_scores = apply_min_new_tokens_mask(
                next_token_scores,
                generated_len=input_ids.shape[-1],
                initial_len=_initial_len,
                min_new_tokens=_min_new_tokens,
                blocked_token_ids=_blocked_stop_ids,
            )
            next_tokens = sample_next_tokens(next_token_scores)

        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)
            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )
        model_kwargs.update(vcd_static)
        if images_cd is not None:
            model_kwargs["images_cd"] = images_cd

        if _use_cd and _neg_outputs is not None:
            if images_cd is not None:
                # Standard VCD: update noisy-image branch KV cache
                model_kwargs_cd = self._update_model_kwargs_for_generation(
                    _neg_outputs, model_kwargs_cd, is_encoder_decoder=self.config.is_encoder_decoder
                )
                model_kwargs_cd.update(vcd_static)
                model_kwargs_cd["images_cd"] = images_cd
            elif maskcd_controller is not None:
                # MaskCD: update masked-branch KV cache
                model_kwargs_maskcd = self._update_model_kwargs_for_generation(
                    _neg_outputs, model_kwargs_maskcd, is_encoder_decoder=self.config.is_encoder_decoder
                )
                model_kwargs_maskcd.update(vcd_static)
            else:
                # ICD: update distorted-branch KV cache and append generated token
                icd_state.model_kwargs_icd = self._update_model_kwargs_for_generation(
                    _neg_outputs, icd_state.model_kwargs_icd, is_encoder_decoder=self.config.is_encoder_decoder
                )
                icd_state.append_token(next_tokens)

        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                .ne(eos_token_id_tensor.unsqueeze(1))
                .prod(dim=0)
            )
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        if stopping_criteria(input_ids, scores):
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    if ascd_controller is not None:
        ascd_controller.deactivate()

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return SampleEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
            )
        return SampleDecoderOnlyOutput(
            sequences=input_ids,
            scores=scores,
            attentions=decoder_attentions,
            hidden_states=decoder_hidden_states,
        )
    return input_ids


def greedy_search(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer=None,
    **model_kwargs,
) -> Union[SampleDecoderOnlyOutput, SampleEncoderDecoderOutput, torch.LongTensor]:
    """VCD-aware greedy search — same as VCD sample() but takes argmax instead of sampling."""
    logits_processor = logits_processor or LogitsProcessorList()
    stopping_criteria = stopping_criteria or StoppingCriteriaList()

    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList(MaxLengthCriteria(max_length=max_length))` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)

    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = (
        torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None
    )
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
    this_peer_finished = False

    vcd_hooks = _pop_vcd_hooks(model_kwargs)
    alpha_controller = _pop_alpha_controller(model_kwargs)
    maskcd_controller = _pop_maskcd_controller(model_kwargs)
    icd_state = _pop_icd_state(model_kwargs)
    ascd_controller = _pop_ascd_controller(model_kwargs)
    vcd_static = {
        k: model_kwargs[k]
        for k in ("cd_alpha", "cd_beta")
        if k in model_kwargs
    }
    images_cd = model_kwargs.get("images_cd")
    model_kwargs_cd = model_kwargs.copy()
    model_kwargs_maskcd = model_kwargs.copy() if maskcd_controller is not None else None
    _use_cd = images_cd is not None or maskcd_controller is not None or icd_state is not None
    vcd_step = 0

    _initial_len = input_ids.shape[-1]
    _min_new_tokens = get_min_new_tokens()
    _blocked_stop_ids = token_ids_to_block_early_stop(eos_token_id, pad_token_id)

    while True:
        if synced_gpus:
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            if this_peer_finished_flag.item() == 0.0:
                break

        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        if ascd_controller is not None:
                ascd_controller.activate_positive()

        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if ascd_controller is not None:
            ascd_controller.deactivate()

        if synced_gpus and this_peer_finished:
            continue

        next_token_logits = outputs.logits[:, -1, :]

        _neg_outputs = None
        if _use_cd:
            if images_cd is not None:
                model_inputs_cd = self.prepare_inputs_for_generation_cd(input_ids, **model_kwargs_cd)
                _neg_outputs = self(
                    **model_inputs_cd,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                )
            elif maskcd_controller is not None:
                model_inputs_maskcd = self.prepare_inputs_for_generation(input_ids, **model_kwargs_maskcd)
                maskcd_controller.activate()
                _neg_outputs = self(
                    **model_inputs_maskcd,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                )
                maskcd_controller.deactivate()
            else:
                model_inputs_icd = self.prepare_inputs_for_generation(
                    icd_state.input_ids_icd,
                    **{**icd_state.model_kwargs_icd,
                       "attention_mask": icd_state.attention_mask_icd},
                )
                _neg_outputs = self(
                    **model_inputs_icd,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                )

            next_token_logits_cd = _neg_outputs.logits[:, -1, :]

            cd_alpha = model_kwargs.get("cd_alpha")
            cd_alpha = 0.5 if cd_alpha is None else float(cd_alpha)
            cd_beta = model_kwargs.get("cd_beta")
            cd_beta = 0.1 if cd_beta is None else float(cd_beta)

            if alpha_controller is not None:
                cd_alpha = float(
                    alpha_controller.get_alpha(
                        vcd_step,
                        next_token_logits,
                        next_token_logits_cd,
                    )
                )
                _runtime = getattr(alpha_controller, "model", None)
                _gate = getattr(_runtime, "_last_gate", None)
                _mag  = getattr(_runtime, "_last_mag",  None)
                if _gate is not None:
                    print(f"  step={vcd_step:3d}  gate={int(_gate >= 0.5)}  mag={_mag:.4f}  alpha={cd_alpha:.4f}")
                else:
                    print(f"  step={vcd_step:3d}  alpha={cd_alpha:.4f}")

            cutoff = torch.log(torch.tensor(cd_beta, device=next_token_logits.device)) + next_token_logits.max(
                dim=-1, keepdim=True
            ).values

            if icd_state is not None:
                contrastive_logits = next_token_logits - cd_alpha * next_token_logits_cd
            else:
                contrastive_logits = (1 + cd_alpha) * next_token_logits - cd_alpha * next_token_logits_cd

            cd_logits_after_apc = contrastive_logits.masked_fill(
                next_token_logits < cutoff, -float("inf")
            )

            next_token_scores = logits_processor(input_ids, cd_logits_after_apc)
            next_token_scores = apply_min_new_tokens_mask(
                next_token_scores,
                generated_len=input_ids.shape[-1],
                initial_len=_initial_len,
                min_new_tokens=_min_new_tokens,
                blocked_token_ids=_blocked_stop_ids,
            )
            # Greedy: argmax of VCD-modified distribution
            next_tokens = torch.argmax(next_token_scores, dim=-1)

            if alpha_controller is not None:
                alpha_controller.commit_step_features(
                    next_token_logits,
                    next_token_logits_cd,
                    int(next_tokens[0].item()),
                )

            _notify_hooks(
                vcd_hooks,
                step=vcd_step,
                pos_logits=next_token_logits,
                neg_logits=next_token_logits_cd,
                contrastive_logits=contrastive_logits,
                cd_logits_after_apc=cd_logits_after_apc,
                vcd_logits=next_token_scores,
                next_tokens=next_tokens,
                cd_alpha=cd_alpha,
                cd_beta=cd_beta,
            )
            vcd_step += 1
        else:
            next_token_scores = logits_processor(input_ids, next_token_logits)
            next_token_scores = apply_min_new_tokens_mask(
                next_token_scores,
                generated_len=input_ids.shape[-1],
                initial_len=_initial_len,
                min_new_tokens=_min_new_tokens,
                blocked_token_ids=_blocked_stop_ids,
            )
            next_tokens = torch.argmax(next_token_scores, dim=-1)

        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)
            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())

        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )
        model_kwargs.update(vcd_static)
        if images_cd is not None:
            model_kwargs["images_cd"] = images_cd

        if _use_cd and _neg_outputs is not None:
            if images_cd is not None:
                model_kwargs_cd = self._update_model_kwargs_for_generation(
                    _neg_outputs, model_kwargs_cd, is_encoder_decoder=self.config.is_encoder_decoder
                )
                model_kwargs_cd.update(vcd_static)
                model_kwargs_cd["images_cd"] = images_cd
            elif maskcd_controller is not None:
                model_kwargs_maskcd = self._update_model_kwargs_for_generation(
                    _neg_outputs, model_kwargs_maskcd, is_encoder_decoder=self.config.is_encoder_decoder
                )
                model_kwargs_maskcd.update(vcd_static)
            else:
                icd_state.model_kwargs_icd = self._update_model_kwargs_for_generation(
                    _neg_outputs, icd_state.model_kwargs_icd, is_encoder_decoder=self.config.is_encoder_decoder
                )
                icd_state.append_token(next_tokens)

        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                .ne(eos_token_id_tensor.unsqueeze(1))
                .prod(dim=0)
            )
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        if stopping_criteria(input_ids, scores):
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return SampleEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                encoder_attentions=None,
                encoder_hidden_states=None,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
            )
        return SampleDecoderOnlyOutput(
            sequences=input_ids,
            scores=scores,
            attentions=decoder_attentions,
            hidden_states=decoder_hidden_states,
        )
    return input_ids


def evolve_vcd_sampling() -> None:
    """Replace transformers GenerationMixin.sample with VCD-aware sampling."""
    transformers.generation.utils.GenerationMixin.sample = sample
    transformers.generation.utils.GenerationMixin._sample = sample
    transformers.generation.utils.GenerationMixin.greedy_search = greedy_search
    transformers.generation.utils.GenerationMixin._greedy_search = greedy_search


__all__ = ["sample", "evolve_vcd_sampling", "set_min_new_tokens"]

# ----------------------------------------------------------------------
# Các hàm quản lý số lượng token tối thiểu & Monkey-Patching
# ----------------------------------------------------------------------

_MIN_NEW_TOKENS = 0

def evolve_vcd_sampling():
    """
    Ghi đè (Monkey-patch) phương pháp sample mặc định của Hugging Face 
    bằng hàm sample tùy chỉnh hỗ trợ VCD / ASCD / LGVCD / TAVCD.
    """
    import transformers.generation.utils as gen_utils
    gen_utils.GenerationMixin.sample = sample