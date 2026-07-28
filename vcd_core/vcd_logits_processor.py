"""VCDLogitsProcessor — VCD contrastive decoding cho standard HuggingFace models.

Dùng cho các model không có custom modeling (e.g. Qwen2.5-VL) thay vì
patch greedy_search. Negative branch được prefill một lần rồi cache KV.

Hỗ trợ:
  - VCD thuần (noisy-image negative branch)
  - LGVCD (adaptive alpha via MLP controller)
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from transformers.generation.logits_process import LogitsProcessor


class VCDLogitsProcessor(LogitsProcessor):
    """Áp dụng Adaptive Plausibility Constraint + contrastive logit adjustment.

    Args:
        model: model dùng để chạy negative branch (cùng model instance, không load thêm).
        neg_inputs: dict chứa đầy đủ input cho negative branch (input_ids, attention_mask,
                    pixel_values noisy, image_grid_thw). Phải ở đúng device.
        cd_alpha: contrastive strength α.
        cd_beta: APC cutoff β.
        alpha_controller: LGVCD controller (optional). Nếu None → alpha cố định.
        topk: số logits lấy cho LGVCD feature extraction.
        greedy: True nếu greedy decoding (dùng argmax để xác định chosen_token).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        neg_inputs: dict,
        cd_alpha: float = 0.5,
        cd_beta: float = 0.1,
        alpha_controller: Optional[object] = None,
        topk: int = 50,
        greedy: bool = True,
    ) -> None:
        self.model = model
        self.neg_inputs = neg_inputs
        self.cd_alpha = cd_alpha
        self.cd_beta = cd_beta
        self.alpha_controller = alpha_controller
        self.topk = topk
        self.greedy = greedy

        # KV cache của negative branch — None ở bước đầu, được điền tại step 0
        self._neg_past_kv = None

        # Đếm số bước decode đã qua (dùng cho LGVCD rel_position feature)
        self._step = 0

        # InternVL2 tách VisionEncoder + LM thành hai module riêng.
        # Step 1+ chỉ cần LM (đã có KV cache từ step 0) — không cần vision encoder.
        # getattr fallback về chính model nếu không có thuộc tính language_model (Qwen).
        self._lm = getattr(model, "language_model", model)

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Hook được HuggingFace gọi tại mỗi bước decode.

        Args:
            input_ids: [batch, seq_len] — chuỗi token đã sinh ra đến bước hiện tại.
            scores:    [batch, vocab]   — logit từ positive branch (ảnh gốc).
        Returns:
            Logit đã điều chỉnh theo CD formula, shape [batch, vocab].
        """
        # ── Chạy negative branch ─────────────────────────────────────────────
        if self._neg_past_kv is None:
            # Bước 0: prefill toàn bộ câu hỏi + ảnh nhiễu để khởi tạo KV cache
            out = self.model(**self.neg_inputs, use_cache=True)
            self._neg_past_kv = out.past_key_values
            neg_logits = out.logits[:, -1, :]
        else:
            # Bước 1+: chỉ forward token cuối qua LM (bỏ qua vision encoder).
            # Dùng self._lm thay vì self.model để tránh crash trên InternVL2
            # khi không có pixel_values (vision encoder đã xử lý ở step 0).
            last_tok = input_ids[:, -1:]
            out = self._lm(
                input_ids=last_tok,
                past_key_values=self._neg_past_kv,
                use_cache=True,
            )
            self._neg_past_kv = out.past_key_values
            neg_logits = out.logits[:, -1, :]

        # ── Xác định alpha ───────────────────────────────────────────────────
        alpha = self.cd_alpha  # mặc định: alpha cố định (VCD thuần)

        if self.alpha_controller is not None:
            ctrl = self.alpha_controller
            if callable(getattr(ctrl, "get_alpha", None)):
                # LGVCD / TAVCD: controller predict alpha thích nghi theo bước
                alpha = ctrl.get_alpha(self._step, scores, neg_logits)
                runtime = getattr(ctrl, "model", None)
                gate = getattr(runtime, "_last_gate", None)
                mag  = getattr(runtime, "_last_mag",  None)
                if gate is not None:
                    print(f"  step={self._step:3d}  gate={int(gate >= 0.5)}  mag={mag:.4f}  alpha={alpha:.4f}")
                else:
                    print(f"  step={self._step:3d}  alpha={alpha:.4f}")
            else:
                # Legacy path cho infer_qwen25.py (shim cũ)
                alpha = self._get_lgvcd_alpha(scores, neg_logits, input_ids)

        # ── Adaptive Plausibility Constraint (APC) ───────────────────────────
        # cutoff = log(β) + max(scores): chỉ giữ token có logit đủ lớn
        # Mục đích: ngăn CD tăng xác suất token vốn đã không plausible theo pos branch
        cutoff = math.log(self.cd_beta) + scores.max(dim=-1, keepdim=True).values

        # CD formula: cd_logits = (1+α)*pos - α*neg = pos + α*(pos - neg)
        cd_logits = (1.0 + alpha) * scores - alpha * neg_logits

        # Áp APC: token nằm dưới cutoff bị loại khỏi vùng hợp lệ
        cd_logits = torch.where(scores >= cutoff, cd_logits,
                                torch.full_like(cd_logits, -float("inf")))

        self._step += 1
        return cd_logits

    def _get_lgvcd_alpha(
        self,
        pos_logits: torch.Tensor,
        neg_logits: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> float:
        """Legacy path: extract feature và chạy LGVCD controller (dùng trong infer_qwen25.py).

        Đường dẫn mới dùng AdaptiveAlphaController.get_alpha() — xem controller.py.
        """
        from vcd_core.sampling_utils import extract_step_features, zscore_row

        k = self.topk
        batch = 0  # single-sample inference

        # Lấy top-k logit của pos branch
        pos_topk = torch.topk(pos_logits[batch], k)

        # Lấy giá trị neg tại cùng vị trí top-k của pos
        neg_at_pos = neg_logits[batch][pos_topk.indices]

        # Proxy chosen token: greedy argmax trước khi áp CD
        chosen_id = int(pos_logits[batch].argmax())

        step_dict = {
            "chosen_token_id": chosen_id,
            "pos_topk": {
                "token_ids": pos_topk.indices.tolist(),
                "logits": pos_topk.values.tolist(),
            },
            "neg_topk": {
                "token_ids": pos_topk.indices.tolist(),
                "logits": neg_at_pos.tolist(),
            },
        }

        ctrl = self.alpha_controller

        # Tính 13 feature online tại bước hiện tại
        feats = extract_step_features(
            step_dict,
            step_index=self._step,
            n_steps=ctrl.max_steps_hint or 200,
            prior_delta_h=ctrl.prior_delta_h,
            prior_kl=ctrl.prior_kl,
        )

        # Cập nhật lịch sử momentum cho bước tiếp theo
        ctrl.prior_delta_h.append(feats["delta_H"])
        ctrl.prior_kl.append(feats["KL"])

        # Z-score normalize theo stats của training set
        z = zscore_row(feats, ctrl.stats)
        z_tensor = torch.tensor(
            [z[c] for c in ctrl.z_columns],
            dtype=torch.float32,
            device=next(ctrl.model.parameters()).device,
        ).unsqueeze(0)

        # Forward qua MLP → scalar alpha
        with torch.no_grad():
            alpha_t = ctrl.model(z_tensor).squeeze().item()

        return float(alpha_t)
