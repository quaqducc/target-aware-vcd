"""Oracle alpha labeling: both onset types promote a GT token to rank 1."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labeling import label_row_for_step  # noqa: E402

# Figure 4 example: ℓ+ and ℓ- over the logged support, sorted by ℓ+.
_TOKENS = [" kite", " fr", " flying", " outdoor", " disc"]
_IDS = [11, 12, 13, 14, 15]
_POS = [8.60, 7.70, 6.90, 6.30, 5.80]
_NEG = [7.40, 8.40, 7.50, 6.80, 6.20]
_CHAIR = SimpleNamespace(inverse_synonym_dict={"kite": "kite", "frisbee": "frisbee"})


def _step(chosen_id=11, with_strs=True):
    pos_topk = {"token_ids": _IDS, "logits": _POS}
    if with_strs:
        pos_topk["token_strs"] = _TOKENS
    return {
        "chosen_token_id": chosen_id,
        "pos_topk": pos_topk,
        "neg_topk": {"token_ids": _IDS, "logits": _NEG},
    }


def _label(step, *, hallu, gt, tokenizer=None):
    return label_row_for_step(step, step_type="object_onset", chair_hallu=hallu,
                              gt_objects=gt, chair=_CHAIR, tokenizer=tokenizer)


def test_hallucination_onset_promotes_gt_with_largest_alpha():
    lab = _label(_step(), hallu=True, gt={"frisbee"})
    # frisbee overtakes kite only for alpha < -0.47; the largest grid value there is -0.6.
    assert lab["label_status"] == "labeled_hallu"
    assert lab["alpha_target"] == pytest.approx(-0.6)
    assert lab["loss_weight"] == 1.0


def test_correct_onset_keeps_generated_token_on_top():
    lab = _label(_step(), hallu=False, gt={"kite"})
    assert lab["label_status"] == "labeled_correct"
    assert lab["alpha_target"] == pytest.approx(4.0)


def test_hallucination_without_gt_in_topk_is_masked():
    lab = _label(_step(), hallu=True, gt={"dog"})
    assert lab["label_status"] == "no_gt_in_topk"
    assert lab["loss_weight"] == 0.0
    assert lab["alpha_target"] is None


def test_decodes_ids_with_tokenizer_when_strings_missing():
    tokenizer = SimpleNamespace(decode=lambda ids: _TOKENS[_IDS.index(ids[0])])
    lab = _label(_step(with_strs=False), hallu=True, gt={"frisbee"}, tokenizer=tokenizer)
    assert lab["alpha_target"] == pytest.approx(-0.6)


def test_missing_strings_and_tokenizer_raises():
    with pytest.raises(ValueError, match="token_strs"):
        _label(_step(with_strs=False), hallu=True, gt={"frisbee"})


def test_non_onset_is_unlabelled():
    lab = label_row_for_step(_step(), step_type="non_object", chair_hallu=False,
                             gt_objects=set(), chair=_CHAIR, tokenizer=None)
    assert lab["label_status"] == "non_onset"
    assert lab["loss_weight"] == 0.0
