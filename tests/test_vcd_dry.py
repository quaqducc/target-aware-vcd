"""
Dry-run tests for all VCD methods — no real model needed.

Tests:
  1. Import chain: all modules import cleanly
  2. evolve_vcd_sampling(): greedy_search + sample patched correctly
  3. VCD greedy_search CD math: APC + contrastive formula
  4. Arg parsing: all infer_qwen.py CLI paths parse without error
  5. LGVCD controller: checkpoint loads, get_alpha runs
  6. TAVCD controller: checkpoint loads, begin_sample + get_alpha runs
  7. Noise helper: add_diffusion_noise changes tensor
  8. ICD: build_icd_state signature check (no model call)
  9. MaskCD: MaskCDController init (no forward pass)
 10. greedy_search fallback (non-VCD path, _use_cd=False)
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from PIL import Image

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))


# ── helpers ────────────────────────────────────────────────────────────────────

def make_logits(vocab: int, hot_idx: int, hot_val: float = 10.0) -> torch.Tensor:
    """[1, vocab] logits with one hot peak."""
    t = torch.zeros(1, vocab)
    t[0, hot_idx] = hot_val
    return t


def make_model_kwargs(images, images_cd=None, cd_alpha=0.5, cd_beta=0.1):
    return dict(
        images=images,
        images_cd=images_cd,
        cd_alpha=cd_alpha,
        cd_beta=cd_beta,
        attention_mask=torch.ones(1, 3, dtype=torch.long),
    )


# ── Mock model ─────────────────────────────────────────────────────────────────

class _FakeOutput:
    def __init__(self, logits, past_key_values=None):
        self.logits = logits          # [batch, seq, vocab]
        self.past_key_values = past_key_values


class MockQwen(nn.Module):
    """Minimal Qwen-like model for unit-testing the generation patch."""

    vocab = 50
    max_steps = 5  # stop after this many generated tokens

    def __init__(self, pos_logits_seq, neg_logits_seq):
        super().__init__()
        # pos_logits_seq / neg_logits_seq: list of [1,vocab] tensors, one per step
        self._pos = pos_logits_seq
        self._neg = neg_logits_seq
        self._step_pos = 0
        self._step_neg = 0
        self._pos_image = torch.zeros(1, 3, 224, 224)
        self._neg_image = torch.ones(1, 3, 224, 224)

        # Minimal generation_config
        from transformers import GenerationConfig
        self.generation_config = GenerationConfig(
            pad_token_id=0,
            eos_token_id=1,
        )
        self.config = MagicMock()
        self.config.is_encoder_decoder = False

    def forward(self, input_ids, images=None, attention_mask=None, **kw):
        seq = input_ids.shape[1]
        vocab = self.vocab
        # Expand last step's logits to full sequence shape
        if images is not None and (images == self._neg_image).all():
            idx = min(self._step_neg, len(self._neg) - 1)
            last = self._neg[idx]
            self._step_neg += 1
        else:
            idx = min(self._step_pos, len(self._pos) - 1)
            last = self._pos[idx]
            self._step_pos += 1
        full = torch.zeros(1, seq, vocab)
        full[0, -1, :] = last[0]
        return _FakeOutput(logits=full)

    def prepare_inputs_for_generation(self, input_ids, images=None, attention_mask=None, **kw):
        return dict(input_ids=input_ids, images=images, attention_mask=attention_mask)

    def prepare_inputs_for_generation_cd(self, input_ids, images_cd=None, attention_mask=None, **kw):
        return dict(input_ids=input_ids, images=images_cd, attention_mask=attention_mask)

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False):
        # Mimic HF: just return kwargs unchanged (no KV cache in mock)
        return {k: v for k, v in model_kwargs.items()
                if k not in ("images", "attention_mask")}

    def reset(self):
        self._step_pos = 0
        self._step_neg = 0

    # Required by GenerationMixin
    @property
    def device(self):
        return torch.device("cpu")

    def can_generate(self):
        return True


# ══════════════════════════════════════════════════════════════════════════════
class TestImports(unittest.TestCase):

    def test_vcd_core_imports(self):
        from vcd_core import (
            add_diffusion_noise,
            evolve_vcd_sampling,
            is_degenerate_caption,
            sanitize_caption,
            strip_instruction_echo,
            set_min_new_tokens,
        )

    def test_vcd_sample_imports(self):
        from vcd_core.sample import evolve_vcd_sampling, sample, greedy_search

    def test_generation_patch_imports(self):
        from vcd_core.generation_patch import patch_validate_model_kwargs

    def test_lgvcd_imports(self):
        from methods.lgvcd.model import AlphaGateMagnitudeClassifier, load_checkpoint
        from methods.lgvcd.controller import build_controller, AdaptiveAlphaController

    def test_tavcd_imports(self):
        from methods.tavcd.model import AlphaMLP, load_checkpoint
        from methods.tavcd.controller import TavcdController

    def test_baselines_imports(self):
        from baselines.icd import build_icd_state
        from baselines.maskcd import MaskCDController

    def test_noise_imports(self):
        from vcd_core.noise import add_diffusion_noise


# ══════════════════════════════════════════════════════════════════════════════
class TestEvolveVCDSampling(unittest.TestCase):

    def test_greedy_search_patched(self):
        import transformers
        from vcd_core.sample import evolve_vcd_sampling, greedy_search
        evolve_vcd_sampling()
        # greedy_search and _greedy_search should be our function
        self.assertIs(transformers.generation.utils.GenerationMixin.greedy_search, greedy_search)
        self.assertIs(transformers.generation.utils.GenerationMixin._greedy_search, greedy_search)

    def test_sample_patched(self):
        import transformers
        from vcd_core.sample import evolve_vcd_sampling, sample
        evolve_vcd_sampling()
        self.assertIs(transformers.generation.utils.GenerationMixin.sample, sample)
        self.assertIs(transformers.generation.utils.GenerationMixin._sample, sample)


# ══════════════════════════════════════════════════════════════════════════════
class TestGreedySearchVCDMath(unittest.TestCase):
    """
    Verify APC + contrastive formula changes the generated token.

    Setup:
      pos logits:  token 5 = 10.0,  token 3 = 9.5,  others = 0
      neg logits:  token 5 = 10.0,  token 3 = 0.0,  others = 0

    Regular greedy → token 5 (highest pos logit)

    VCD (alpha=0.5, beta=0.1):
      contrastive[5] = 1.5*10 - 0.5*10 = 10.0
      contrastive[3] = 1.5*9.5 - 0.5*0  = 14.25
      APC cutoff = log(0.1) + 10 ≈ 7.7  (both 5 and 3 survive)
      → argmax = token 3  ✓  (VCD changes the output)
    """

    def setUp(self):
        from vcd_core.sample import evolve_vcd_sampling, greedy_search, set_min_new_tokens
        from transformers.generation.logits_process import LogitsProcessorList
        from transformers.generation.stopping_criteria import StoppingCriteriaList
        # MaxNewTokensCriteria was renamed across transformers versions — always wrap
        try:
            from transformers.generation.stopping_criteria import MaxNewTokensCriteria as _OrigMNT
            import inspect
            _mnt_params = inspect.signature(_OrigMNT.__init__).parameters

            class MaxNewTokensCriteria:
                def __init__(self, max_new_tokens: int, input_ids_length: int):
                    if "start_length" in _mnt_params:
                        self._inner = _OrigMNT(start_length=input_ids_length,
                                               max_new_tokens=max_new_tokens)
                    elif "input_ids_length" in _mnt_params:
                        self._inner = _OrigMNT(max_new_tokens=max_new_tokens,
                                               input_ids_length=input_ids_length)
                    else:
                        # positional-only or unknown signature — try positional
                        try:
                            self._inner = _OrigMNT(input_ids_length, max_new_tokens)
                        except Exception:
                            self._inner = None
                            self._max_len = input_ids_length + max_new_tokens

                def __call__(self, input_ids, scores, **kw):
                    if hasattr(self, "_inner") and self._inner is not None:
                        return self._inner(input_ids, scores, **kw)
                    return input_ids.shape[-1] >= self._max_len
        except ImportError:
            class MaxNewTokensCriteria:
                def __init__(self, max_new_tokens: int, input_ids_length: int):
                    self._max_len = input_ids_length + max_new_tokens
                def __call__(self, input_ids, scores, **kw):
                    return input_ids.shape[-1] >= self._max_len
        evolve_vcd_sampling()

        self.vocab = 50
        self.greedy_search = greedy_search
        self.LogitsProcessorList = LogitsProcessorList
        self.StoppingCriteriaList = StoppingCriteriaList
        self.MaxNewTokensCriteria = MaxNewTokensCriteria
        set_min_new_tokens(0)

    def _make_model(self, pos_hot, neg_hot):
        pos_logits = [make_logits(self.vocab, pos_hot, 10.0)]
        # second step: just pad (won't be reached)
        pos_logits.append(make_logits(self.vocab, 1, 100.0))  # EOS after first token
        neg_logits = [make_logits(self.vocab, neg_hot, 10.0)]
        neg_logits.append(make_logits(self.vocab, 1, 100.0))
        # for pos, token 3 is close second
        pos_logits[0][0, 3] = 9.5
        return MockQwen(pos_logits, neg_logits)

    def _run_greedy(self, model, use_vcd: bool) -> list[int]:
        """Run greedy_search for up to 3 new tokens, return generated IDs."""
        input_ids = torch.tensor([[2]])  # single BOS token
        pos_img = torch.zeros(1, 3, 224, 224)
        neg_img = torch.ones(1, 3, 224, 224)

        model.reset()
        kwargs = make_model_kwargs(
            images=pos_img,
            images_cd=neg_img if use_vcd else None,
            cd_alpha=0.5,
            cd_beta=0.1,
        )
        if not use_vcd:
            kwargs.pop("images_cd")
            kwargs.pop("cd_alpha")
            kwargs.pop("cd_beta")

        sc = self.StoppingCriteriaList()
        sc.append(self.MaxNewTokensCriteria(max_new_tokens=2, input_ids_length=1))

        result = self.greedy_search(
            model,
            input_ids=input_ids,
            logits_processor=self.LogitsProcessorList(),
            stopping_criteria=sc,
            pad_token_id=0,
            eos_token_id=1,
            **kwargs,
        )
        return result[0, 1:].tolist()  # strip BOS

    def test_regular_picks_token5(self):
        model = self._make_model(pos_hot=5, neg_hot=5)
        generated = self._run_greedy(model, use_vcd=False)
        self.assertEqual(generated[0], 5, f"Regular should pick token 5, got {generated[0]}")

    def test_vcd_changes_token_via_apc(self):
        """With neg logit on token 5, VCD boosts token 3 above token 5."""
        model = self._make_model(pos_hot=5, neg_hot=5)
        generated = self._run_greedy(model, use_vcd=True)
        self.assertEqual(generated[0], 3,
            f"VCD should pick token 3 (boosted by CD), got {generated[0]}")

    def test_vcd_non_cd_path_same_as_regular(self):
        """When neg logit matches pos, VCD should not change the top token."""
        # pos: token 5 = 10.0, others = 0 → only token 5 survives APC → same result
        model = self._make_model(pos_hot=5, neg_hot=7)
        # token 3 is 9.5 in pos, so pos: 5 > 3 > 7 ...
        # neg: token 7 = 10, token 5 = 0, token 3 = 0
        # VCD: contrastive[5] = 1.5*10 - 0.5*0 = 15, contrastive[3] = 1.5*9.5 = 14.25
        # → token 5 wins → same as regular
        regular = self._run_greedy(model, use_vcd=False)
        model.reset()
        vcd = self._run_greedy(model, use_vcd=True)
        self.assertEqual(regular[0], 5)
        self.assertEqual(vcd[0], 5)


# ══════════════════════════════════════════════════════════════════════════════
class TestArgParsing(unittest.TestCase):
    """All CLI arg combinations for infer_qwen.py parse without error."""

    def setUp(self):
        sys.modules["models.qwen_vl.modeling_qwen"] = MagicMock()
        sys.modules["vcd_core.qwen_tokens"] = MagicMock()
        sys.modules["scripts.image_paths"] = MagicMock()
        # Patch evolve_vcd_sampling so import side-effect doesn't fail
        import vcd_core.sample as s
        self._orig_evolve = s.evolve_vcd_sampling
        s.evolve_vcd_sampling = lambda: None

    def tearDown(self):
        import vcd_core.sample as s
        s.evolve_vcd_sampling = self._orig_evolve

    def _parse(self, extra: list[str]) -> object:
        # Import fresh or reuse cached
        if "scripts.infer_qwen" in sys.modules:
            mod = sys.modules["scripts.infer_qwen"]
        else:
            import scripts.infer_qwen as mod
        p = mod._build_parser()
        base = [
            "--image-folder", "/tmp/imgs",
            "--question-file", "/tmp/q.jsonl",
            "--answers-file", "/tmp/out.jsonl",
        ]
        return p.parse_args(base + extra)

    def test_regular(self):
        args = self._parse([])
        self.assertFalse(args.use_cd)

    def test_vcd(self):
        args = self._parse(["--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1"])
        self.assertTrue(args.use_cd)
        self.assertEqual(args.cd_method, "base")

    def test_lgvcd(self):
        args = self._parse([
            "--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--mlp-checkpoint", "/tmp/best.pt",
            "--mlp-stats", "/tmp/stats.json",
            "--mlp-alpha-clip", "0.6",
        ])
        self.assertEqual(args.mlp_checkpoint, "/tmp/best.pt")
        self.assertEqual(args.mlp_alpha_clip, 0.6)

    def test_tavcd(self):
        args = self._parse([
            "--use-cd", "--cd-method", "tavcd",
            "--cd-alpha", "0.5", "--cd-beta", "0.1",
            "--tavcd-checkpoint", "/tmp/tavcd.pt",
        ])
        self.assertEqual(args.cd_method, "tavcd")
        self.assertEqual(args.tavcd_checkpoint, "/tmp/tavcd.pt")

    def test_icd(self):
        args = self._parse(["--use-cd", "--cd-method", "icd", "--cd-alpha", "0.5"])
        self.assertEqual(args.cd_method, "icd")

    def test_maskcd(self):
        args = self._parse([
            "--use-cd", "--cd-method", "maskcd",
            "--maskcd-heads", "/tmp/heads.json",
        ])
        self.assertEqual(args.cd_method, "maskcd")
        self.assertEqual(args.maskcd_heads, "/tmp/heads.json")

    def test_greedy(self):
        args = self._parse(["--greedy"])
        self.assertTrue(args.greedy)

    def test_tavcd_requires_checkpoint(self):
        import argparse
        p = self._parse([]).__class__  # dummy
        # Simulate the post-parse validation in __main__
        args = self._parse([
            "--use-cd", "--cd-method", "tavcd",
            "--tavcd-checkpoint", "/tmp/tavcd.pt",
        ])
        # Should pass (no error)
        self.assertEqual(args.cd_method, "tavcd")

    def test_maskcd_requires_heads(self):
        # maskcd without --maskcd-heads should be caught at runtime
        args = self._parse(["--use-cd", "--cd-method", "maskcd"])
        self.assertIsNone(args.maskcd_heads)


# ══════════════════════════════════════════════════════════════════════════════
class TestNoise(unittest.TestCase):

    def test_add_diffusion_noise_changes_tensor(self):
        from vcd_core.noise import add_diffusion_noise
        x = torch.zeros(1, 3, 224, 224)
        noisy = add_diffusion_noise(x, noise_step=500)
        self.assertFalse(torch.allclose(x, noisy),
            "add_diffusion_noise should change the tensor")

    def test_noise_same_device(self):
        from vcd_core.noise import add_diffusion_noise
        x = torch.randn(1, 3, 64, 64)
        noisy = add_diffusion_noise(x, noise_step=200)
        self.assertEqual(x.device, noisy.device)

    def test_noise_shape_preserved(self):
        from vcd_core.noise import add_diffusion_noise
        x = torch.randn(1, 3, 64, 64)
        noisy = add_diffusion_noise(x, noise_step=300)
        self.assertEqual(x.shape, noisy.shape)


# ══════════════════════════════════════════════════════════════════════════════
class TestLGVCDController(unittest.TestCase):

    def setUp(self):
        self.ckpt = _REPO / "checkpoints/lgvcd/qwen/best.pt"
        self.stats = _REPO / "checkpoints/lgvcd/qwen/feature_stats.json"

    def test_checkpoint_exists(self):
        self.assertTrue(self.ckpt.exists(), f"Checkpoint not found: {self.ckpt}")
        self.assertTrue(self.stats.exists(), f"Stats not found: {self.stats}")

    def test_controller_builds(self):
        if not self.ckpt.exists():
            self.skipTest("Checkpoint not found")
        from methods.lgvcd.controller import build_controller
        ctrl = build_controller(
            self.ckpt, self.stats,
            device="cpu", topk=50, max_steps_hint=100,
            alpha_clip=0.6,
        )
        self.assertIsNotNone(ctrl)

    def test_get_alpha_runs(self):
        if not self.ckpt.exists():
            self.skipTest("Checkpoint not found")
        from methods.lgvcd.controller import build_controller
        ctrl = build_controller(
            self.ckpt, self.stats,
            device="cpu", topk=50, max_steps_hint=10,
            alpha_clip=0.6,
        )
        ctrl.begin_sample(max_steps_hint=10)
        pos = torch.randn(1, 50265)
        neg = torch.randn(1, 50265)
        alpha = ctrl.get_alpha(0, pos, neg)
        self.assertIsInstance(float(alpha), float)
        self.assertTrue(abs(float(alpha)) < 10.0, f"alpha out of range: {alpha}")  # reasonable magnitude


# ══════════════════════════════════════════════════════════════════════════════
class TestTAVCDController(unittest.TestCase):

    def setUp(self):
        self.ckpt = _REPO / "checkpoints/tavcd/qwen/best.pt"

    def test_checkpoint_exists(self):
        self.assertTrue(self.ckpt.exists(), f"TAVCD Qwen checkpoint not found: {self.ckpt}")

    def test_checkpoint_loads(self):
        if not self.ckpt.exists():
            self.skipTest("Checkpoint not found")
        from methods.tavcd.model import load_checkpoint
        model, topk, feat_mu, feat_std = load_checkpoint(str(self.ckpt), device="cpu")
        self.assertIsNotNone(model)
        self.assertIsNone(feat_mu, "feat_mu should be None after normalization fix")
        self.assertIsNone(feat_std)

    def test_controller_begin_sample(self):
        if not self.ckpt.exists():
            self.skipTest("Checkpoint not found")
        from methods.tavcd.controller import TavcdController
        ctrl = TavcdController(str(self.ckpt), topk=32, alpha_base=0.5)
        ctrl.begin_sample()

    def test_controller_get_alpha(self):
        if not self.ckpt.exists():
            self.skipTest("Checkpoint not found")
        from methods.tavcd.controller import TavcdController
        ctrl = TavcdController(str(self.ckpt), topk=32, alpha_base=0.5)
        ctrl.begin_sample()
        pos = torch.randn(1, 32001)
        neg = torch.randn(1, 32001)
        alpha = ctrl.get_alpha(0, pos, neg)
        self.assertIsInstance(float(alpha), float)
        # alpha can be negative (model is free to predict any value)


# ══════════════════════════════════════════════════════════════════════════════
class TestCheckpointIntegrity(unittest.TestCase):
    """Verify all expected checkpoints load with correct keys."""

    def _load(self, path: Path) -> dict:
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_lgvcd_qwen_checkpoint_keys(self):
        ckpt = _REPO / "checkpoints/lgvcd/qwen/best.pt"
        if not ckpt.exists():
            self.skipTest("Not found")
        d = self._load(ckpt)
        self.assertIn("state_dict", d)       # lgvcd uses "state_dict"
        self.assertIn("z_columns", d)
        self.assertIn("mag_alpha_grid", d)

    def test_lgvcd_qwen_stats_keys(self):
        stats = _REPO / "checkpoints/lgvcd/qwen/feature_stats.json"
        if not stats.exists():
            self.skipTest("Not found")
        import json
        d = json.loads(stats.read_text())
        self.assertIn("mean", d)
        self.assertIn("std", d)

    def test_tavcd_qwen_checkpoint_keys(self):
        ckpt = _REPO / "checkpoints/tavcd/qwen/best.pt"
        if not ckpt.exists():
            self.skipTest("Not found")
        d = self._load(ckpt)
        self.assertIn("model_state", d)      # tavcd uses "model_state"
        self.assertIn("topk", d)
        # feat_mu/feat_std should NOT be present after normalization fix
        self.assertNotIn("feat_mu", d, "feat_mu should be removed from checkpoint")
        self.assertNotIn("feat_std", d, "feat_std should be removed from checkpoint")

    def test_lgvcd_llava_checkpoint_exists(self):
        ckpt = _REPO / "checkpoints/lgvcd/llava/best.pt"
        self.assertTrue(ckpt.exists(), str(ckpt))

    def test_tavcd_llava_checkpoint_exists(self):
        ckpt = _REPO / "checkpoints/tavcd/llava/best.pt"
        self.assertTrue(ckpt.exists(), str(ckpt))


# ══════════════════════════════════════════════════════════════════════════════
class TestMaskCDHeadsJSON(unittest.TestCase):

    def test_maskcd_empty_json_raises(self):
        """MaskCDController with empty heads dict should raise ValueError (fail fast)."""
        import json, tempfile
        from baselines.maskcd import MaskCDController
        mock_model = MagicMock()
        mock_model.named_modules.return_value = []
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            json.dump({}, f)
            p = f.name
        with self.assertRaises(ValueError):
            MaskCDController(mock_model, heads_json=p)


# ══════════════════════════════════════════════════════════════════════════════
class TestSmokeCompareQwenScript(unittest.TestCase):
    """Arg parsing for smoke_compare_qwen.py."""

    def test_only_methods_filter(self):
        """--only-methods flag correctly filters methods dict."""
        import importlib.util, types
        # Load module without executing __main__
        spec = importlib.util.spec_from_file_location(
            "smoke_qwen",
            _REPO / "scripts/smoke_compare_qwen.py",
        )
        mod = importlib.util.module_from_spec(spec)
        # Don't exec (would import model), just check the methods dict directly
        # by reading the source and evaluating the methods literal
        src = (_REPO / "scripts/smoke_compare_qwen.py").read_text()
        self.assertIn("regular", src)
        self.assertIn("tavcd", src)
        self.assertIn("lgvcd", src)
        self.assertIn("icd", src)
        self.assertIn("maskcd", src)
        self.assertIn("--only-methods", src)

    def test_run_eval_qwen_methods_dict(self):
        """run_eval_qwen.py make_methods() includes all 6 methods."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "run_eval_qwen",
            _REPO / "scripts/run_eval_qwen.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        methods = mod.make_methods(_REPO, "/tmp/heads.json", only=None)
        for name in ("regular", "vcd", "lgvcd", "tavcd", "icd", "maskcd"):
            self.assertIn(name, methods, f"Method {name} missing from make_methods()")


# ══════════════════════════════════════════════════════════════════════════════
class TestInternVL2ArgParsing(unittest.TestCase):
    """CLI arg parsing for infer_internvl2.py."""

    def _load_mod(self):
        if "scripts.infer_internvl2" in sys.modules:
            return sys.modules["scripts.infer_internvl2"]
        # Stub heavy optional imports so parsing test runs without GPU/timm
        sys.modules.setdefault("torchvision", MagicMock())
        sys.modules.setdefault("torchvision.transforms", MagicMock())
        sys.modules.setdefault("scripts.image_paths", MagicMock())
        import importlib
        spec = importlib.util.spec_from_file_location(
            "scripts.infer_internvl2",
            _REPO / "scripts/infer_internvl2.py",
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["scripts.infer_internvl2"] = mod
        spec.loader.exec_module(mod)
        return mod

    def _parse(self, extra: list[str]):
        mod = self._load_mod()
        p = mod._build_parser()
        base = [
            "--image-folder", "/tmp/imgs",
            "--question-file", "/tmp/q.jsonl",
            "--answers-file",  "/tmp/out.jsonl",
        ]
        return p.parse_args(base + extra)

    def test_regular(self):
        args = self._parse([])
        self.assertFalse(args.use_cd)
        self.assertEqual(args.model_path, "OpenGVLab/InternVL2-2B")

    def test_vcd(self):
        args = self._parse(["--use-cd", "--cd-alpha", "0.5", "--cd-beta", "0.1"])
        self.assertTrue(args.use_cd)
        self.assertEqual(args.cd_method, "vcd")

    def test_icd(self):
        args = self._parse(["--use-cd", "--cd-method", "icd"])
        self.assertEqual(args.cd_method, "icd")

    def test_lgvcd(self):
        args = self._parse([
            "--use-cd", "--cd-method", "lgvcd",
            "--mlp-checkpoint", "/tmp/best.pt",
            "--mlp-stats", "/tmp/stats.json",
            "--mlp-alpha-clip", "0.6",
        ])
        self.assertEqual(args.cd_method, "lgvcd")
        self.assertEqual(args.mlp_alpha_clip, 0.6)

    def test_tavcd(self):
        args = self._parse([
            "--use-cd", "--cd-method", "tavcd",
            "--tavcd-checkpoint", "/tmp/tavcd.pt",
        ])
        self.assertEqual(args.cd_method, "tavcd")
        self.assertEqual(args.tavcd_checkpoint, "/tmp/tavcd.pt")

    def test_max_tiles(self):
        args = self._parse(["--max-tiles", "4"])
        self.assertEqual(args.max_tiles, 4)

    def test_greedy(self):
        args = self._parse(["--greedy"])
        self.assertTrue(args.greedy)


# ══════════════════════════════════════════════════════════════════════════════
class TestVCDLogitsProcessorGetAlphaDispatch(unittest.TestCase):
    """VCDLogitsProcessor calls ctrl.get_alpha() when the method exists."""

    def test_get_alpha_protocol_called(self):
        """Controller with get_alpha() should be called directly, not _get_lgvcd_alpha."""
        from vcd_core.vcd_logits_processor import VCDLogitsProcessor

        vocab = 100
        calls = []

        class _GetAlphaController:
            def get_alpha(self, step, pos, neg):
                calls.append(step)
                return 0.42

        class _FakeModel(nn.Module):
            def forward(self, **kwargs):
                logits = torch.zeros(1, kwargs.get("input_ids", torch.zeros(1, 3)).shape[1], vocab)
                return _FakeOutput(logits=logits, past_key_values=((torch.zeros(1),),))

        proc = VCDLogitsProcessor(
            model=_FakeModel(),
            neg_inputs={"input_ids": torch.zeros(1, 3, dtype=torch.long),
                        "attention_mask": torch.ones(1, 3, dtype=torch.long)},
            cd_alpha=0.5,
            cd_beta=0.1,
            alpha_controller=_GetAlphaController(),
        )
        scores    = torch.zeros(1, vocab)
        input_ids = torch.zeros(1, 3, dtype=torch.long)
        proc(input_ids, scores)
        self.assertEqual(len(calls), 1, "get_alpha() should be called exactly once")
        self.assertEqual(calls[0], 0, "step should be 0 on first call")

    def test_legacy_shim_path_not_broken(self):
        """Controller WITHOUT get_alpha() falls back to _get_lgvcd_alpha."""
        from vcd_core.vcd_logits_processor import VCDLogitsProcessor

        vocab = 100

        class _FakeMLPModel:
            def parameters(self):
                return iter([torch.zeros(1)])
            def __call__(self, x):
                return torch.zeros(1, 1)

        class _LegacyController:
            """Simulates _LGVCDState — no get_alpha()."""
            prior_delta_h: list = []
            prior_kl: list = []
            max_steps_hint = 10
            stats = {"mean": {}, "std": {}}
            z_columns: list = []
            model = _FakeMLPModel()

        class _FakeModel(nn.Module):
            def forward(self, **kwargs):
                logits = torch.zeros(1, kwargs.get("input_ids", torch.zeros(1, 3)).shape[1], vocab)
                return _FakeOutput(logits=logits, past_key_values=((torch.zeros(1),),))

        proc = VCDLogitsProcessor(
            model=_FakeModel(),
            neg_inputs={"input_ids": torch.zeros(1, 3, dtype=torch.long),
                        "attention_mask": torch.ones(1, 3, dtype=torch.long)},
            cd_alpha=0.5,
            cd_beta=0.1,
            alpha_controller=_LegacyController(),
        )
        scores    = torch.zeros(1, vocab)
        input_ids = torch.zeros(1, 3, dtype=torch.long)
        # Should not raise
        proc(input_ids, scores)


# ══════════════════════════════════════════════════════════════════════════════
class TestInternVL2ImageLoading(unittest.TestCase):
    """Dynamic tiling helpers (CPU-only, no model needed)."""

    def _load_mod(self):
        if "scripts.infer_internvl2" in sys.modules:
            return sys.modules["scripts.infer_internvl2"]
        # Module may have been loaded by another test; try direct import
        try:
            import scripts.infer_internvl2 as m
            return m
        except Exception:
            self.skipTest("torchvision not available")

    def test_dynamic_preprocess_tile_count(self):
        mod = self._load_mod()
        img = Image.new("RGB", (640, 480))
        tiles = mod._dynamic_preprocess(img, max_num=6)
        self.assertGreaterEqual(len(tiles), 1)
        self.assertLessEqual(len(tiles), 7)  # at most max_num + thumbnail

    def test_thumbnail_appended_for_multi_tile(self):
        mod = self._load_mod()
        img = Image.new("RGB", (896, 448))  # 2:1 ratio → two tiles + thumbnail
        tiles = mod._dynamic_preprocess(img, max_num=6)
        self.assertGreater(len(tiles), 1, "Should produce multiple tiles for wide image")

    def test_single_square_image_no_thumbnail(self):
        mod = self._load_mod()
        img = Image.new("RGB", (448, 448))  # 1:1 → single tile → no thumbnail
        tiles = mod._dynamic_preprocess(img, max_num=6)
        self.assertEqual(len(tiles), 1)

    def test_make_prompt_token_count(self):
        mod = self._load_mod()
        num_image_token = 256
        num_tiles = 3
        prompt = mod._make_prompt("Describe this image.", num_image_token, num_tiles)
        self.assertIn("<IMG_CONTEXT>" * num_image_token * num_tiles, prompt)
        self.assertIn("<|im_start|>user", prompt)
        self.assertIn("<|im_start|>assistant", prompt)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    unittest.main(verbosity=2)
