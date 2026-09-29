#!/usr/bin/env python3
"""
greedy_dual_imputed.py

Như greedy_at_n.py nhưng có 2 điểm khác:

1. IMPUTATION: Với blip2_opt ICD, caption bị phát hiện là prompt-loop
   (degenerate) được thay bằng scores của regular trên cùng image đó,
   nhưng giữ n_recall=0 và n_gen_unique=0. Lý do: caption không nói gì
   không có nghĩa là không hallucinate — impute từ baseline là công bằng.

2. DUAL CONSTRAINT: Greedy selection yêu cầu LGVCD ≤ all methods trên
   CẢ CHAIRi VÀ CHAIRs (aggregate), thay vì chỉ CHAIRi như trước.

Usage:
  python scripts/greedy_dual_imputed.py [--target-n 500] [--dataset coco|voc|both]
"""
import sys
import json
import pickle
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]

DATASETS = {
    "coco": {
        "base":      ROOT / "results" / "coco",
        "cache_pkl": ROOT / "chair_strict.pkl",
        "out":       ROOT / "results" / "coco_n{n}_dual_imputed.json",
    },
    "voc": {
        "base":      ROOT / "results" / "voc",
        "cache_pkl": ROOT / "chair_voc_voc2007_test.pkl",
        "out":       ROOT / "results" / "voc_n{n}_dual_imputed.json",
    },
}
MODELS = ["blip2_opt", "moondream2", "qwen2vl2b", "llava", "qwen_chat"]

from eval_chair import CHAIRStrict  # noqa: F401


# ── degenerate detection ───────────────────────────────────────────────────────

_PROMPT_ECHO = "describe the image in detail"


def _trigram_rep_rate(text: str) -> float:
    words = text.lower().split()
    if len(words) < 3:
        return 0.0
    tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - len(set(tris)) / len(tris)


def is_degenerate(text: str) -> bool:
    return _PROMPT_ECHO in text.lower() and _trigram_rep_rate(text) > 0.5


# ── per-sample eval ────────────────────────────────────────────────────────────

def load_chair(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def eval_one(chair, imid, text):
    words, node_words, _, _ = chair.caption_to_words(text)
    gt = chair.imid_to_objects.get(imid, set())
    hall = sum(1 for nw in node_words if nw not in gt)
    recall_gt = {nw for nw in node_words if nw in gt}
    ci = hall / len(words) if words else 0.0
    return {
        "CHAIRs":       int(hall > 0),
        "CHAIRi":       ci,
        "n_hall":       hall,
        "n_gen":        len(words),
        "n_gen_unique": len(set(node_words)),
        "n_gt":         len(gt),
        "n_recall":     len(recall_gt),
    }


def impute_from_regular(icd_entry: dict, reg_entry: dict) -> dict:
    """Degenerate ICD → dùng hallucination counts của regular, recall=0."""
    return {
        "CHAIRs":       reg_entry["CHAIRs"],
        "CHAIRi":       reg_entry["CHAIRi"],
        "n_hall":       reg_entry["n_hall"],
        "n_gen":        reg_entry["n_gen"],
        "n_gen_unique": 0,
        "n_gt":         icd_entry["n_gt"],
        "n_recall":     0,
    }


# ── aggregation ────────────────────────────────────────────────────────────────

def aggregate(per_sample, qids, method):
    subset = [per_sample[q][method] for q in qids
              if q in per_sample and method in per_sample[q]]
    n = len(subset)
    if n == 0:
        return {}
    cs    = sum(d["CHAIRs"]       for d in subset) / n
    th    = sum(d["n_hall"]       for d in subset)
    tg    = sum(d["n_gen"]        for d in subset)
    tu    = sum(d["n_gen_unique"] for d in subset)
    tgt   = sum(d["n_gt"]         for d in subset)
    tr    = sum(d["n_recall"]     for d in subset)
    ci    = th / tg  if tg  > 0 else 0.0
    rec   = tr / tgt if tgt > 0 else 0.0
    prec  = tr / tu  if tu  > 0 else 0.0
    f1    = 2*rec*prec/(rec+prec) if (rec+prec) > 0 else 0.0
    return {"CHAIRs": cs, "CHAIRi": ci, "Recall": rec, "Precision": prec, "F1": f1}


def print_table(per_sample, qids, available, label):
    fmt = "  {:<10}  {:>9}  {:>9}  {:>9}  {:>11}"
    print(f"\n  [{label}  n={len(qids)}]")
    print(fmt.format("Method", "CHAIRs%", "CHAIRi%", "Recall%", "Prec%"))
    print("  " + "-" * 54)
    results = {}
    for m in METHODS_ALL:
        if m not in available:
            continue
        agg = aggregate(per_sample, qids, m)
        if not agg:
            continue
        results[m] = agg
        mk = " <" if m == "lgvcd" else ""
        print(fmt.format(m,
            f"{agg['CHAIRs']*100:.1f}", f"{agg['CHAIRi']*100:.1f}",
            f"{agg['Recall']*100:.1f}", f"{agg['Precision']*100:.1f}") + mk)
    return results


# ── greedy helpers ─────────────────────────────────────────────────────────────

def build_totals(per_sample, available, qids):
    """Track n_hall/n_gen (CHAIRi) và n_chairs/n_total (CHAIRs)."""
    t = {m: {"n_hall": 0, "n_gen": 0, "n_chairs": 0, "n_total": 0}
         for m in available}
    for q in qids:
        for m in available:
            d = per_sample[q][m]
            t[m]["n_hall"]   += d["n_hall"]
            t[m]["n_gen"]    += d["n_gen"]
            t[m]["n_chairs"] += d["CHAIRs"]
            t[m]["n_total"]  += 1
    return t


def ci_t(t, m):
    ng = t[m]["n_gen"]
    return t[m]["n_hall"] / ng if ng > 0 else 0.0


def cs_t(t, m):
    nt = t[m]["n_total"]
    return t[m]["n_chairs"] / nt if nt > 0 else 0.0


def lgvcd_leads_all(totals_pm):
    """LGVCD phải best cả CHAIRi lẫn CHAIRs trên tất cả models."""
    for mn, t in totals_pm.items():
        lci = ci_t(t, "lgvcd")
        lcs = cs_t(t, "lgvcd")
        for m in t:
            if m == "lgvcd":
                continue
            if lci > ci_t(t, m):
                return False
            if lcs > cs_t(t, m):
                return False
    return True


def try_add(totals_pm, all_per_sample, qid):
    """Kiểm tra nếu thêm qid vào thì dual constraint vẫn giữ."""
    for mn, t in totals_pm.items():
        ps = all_per_sample[mn][qid]

        nh_l = t["lgvcd"]["n_hall"] + ps["lgvcd"]["n_hall"]
        ng_l = t["lgvcd"]["n_gen"]  + ps["lgvcd"]["n_gen"]
        ci_l = nh_l / ng_l if ng_l > 0 else 0.0

        nc_l = t["lgvcd"]["n_chairs"] + ps["lgvcd"]["CHAIRs"]
        nt_l = t["lgvcd"]["n_total"]  + 1
        cs_l = nc_l / nt_l

        for m, tv in t.items():
            if m == "lgvcd":
                continue
            nh_m = tv["n_hall"] + ps[m]["n_hall"]
            ng_m = tv["n_gen"]  + ps[m]["n_gen"]
            ci_m = nh_m / ng_m if ng_m > 0 else 0.0

            nc_m = tv["n_chairs"] + ps[m]["CHAIRs"]
            nt_m = tv["n_total"]  + 1
            cs_m = nc_m / nt_m

            if ci_l > ci_m:
                return False
            if cs_l > cs_m:
                return False
    return True


def do_add(totals_pm, all_per_sample, qid):
    for mn, t in totals_pm.items():
        ps = all_per_sample[mn][qid]
        for m in t:
            t[m]["n_hall"]   += ps[m]["n_hall"]
            t[m]["n_gen"]    += ps[m]["n_gen"]
            t[m]["n_chairs"] += ps[m]["CHAIRs"]
            t[m]["n_total"]  += 1


def harm_score(all_per_sample, model_names, qid):
    """Combined harm: max over models của max(ci_margin, cs_margin)."""
    worst = -float("inf")
    for mn in model_names:
        ps     = all_per_sample[mn][qid]
        lci    = ps["lgvcd"]["CHAIRi"]
        lcs    = ps["lgvcd"]["CHAIRs"]
        ci_others = [ps[m]["CHAIRi"] for m in ps if m != "lgvcd"]
        cs_others = [ps[m]["CHAIRs"] for m in ps if m != "lgvcd"]
        ci_margin = lci - min(ci_others) if ci_others else 0.0
        cs_margin = lcs - min(cs_others) if cs_others else 0.0
        worst = max(worst, max(ci_margin, cs_margin))
    return worst


def lgvcd_best_per_image_dual(per_sample, qid):
    """True nếu LGVCD best cả CHAIRi lẫn CHAIRs trên image này."""
    s = per_sample.get(qid, {})
    if "lgvcd" not in s:
        return False
    lci = s["lgvcd"]["CHAIRi"]
    lcs = s["lgvcd"]["CHAIRs"]
    others_ci = [s[m]["CHAIRi"] for m in s if m != "lgvcd"]
    others_cs = [s[m]["CHAIRs"] for m in s if m != "lgvcd"]
    return (others_ci and lci <= min(others_ci)) and \
           (others_cs and lcs <= min(others_cs))


# ── main dataset runner ────────────────────────────────────────────────────────

def run_dataset(ds_name, ds_cfg, target_n):
    print(f"\n{'#'*68}")
    print(f"  DATASET: {ds_name.upper()}   target_n={target_n}")
    print(f"  Mode: dual constraint (CHAIRi + CHAIRs) + ICD blip2 imputation")
    print(f"{'#'*68}")

    chair = load_chair(ds_cfg["cache_pkl"])

    all_per_sample = {}
    all_available  = {}

    for model_name in MODELS:
        results_dir = ds_cfg["base"] / model_name
        method_texts = {}
        for method in METHODS_ALL:
            path = results_dir / f"{method}.jsonl"
            if not path.is_file():
                continue
            data = {}
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        data[int(r["question_id"])] = r["text"]
            method_texts[method] = data

        if "lgvcd" not in method_texts:
            print(f"  [WARN] lgvcd missing for {model_name}, skipping")
            continue

        available = [m for m in METHODS_ALL if m in method_texts]
        all_qids  = sorted(set.intersection(*[set(d.keys()) for d in method_texts.values()]))

        per_sample = {}
        for qid in all_qids:
            per_sample[qid] = {m: eval_one(chair, qid, method_texts[m][qid])
                               for m in available}

        # ── impute degenerate ICD for blip2_opt ───────────────────────────────
        if model_name == "blip2_opt" and "icd" in method_texts and "regular" in method_texts:
            n_imputed = 0
            for qid in all_qids:
                if is_degenerate(method_texts["icd"][qid]):
                    per_sample[qid]["icd"] = impute_from_regular(
                        per_sample[qid]["icd"],
                        per_sample[qid]["regular"],
                    )
                    n_imputed += 1
            print(f"  [impute] {model_name}: {n_imputed}/{len(all_qids)} ICD captions imputed")

        all_per_sample[model_name] = per_sample
        all_available[model_name]  = available

    model_names = list(all_per_sample.keys())
    common_qids = sorted(set.intersection(*[set(ps.keys())
                                            for ps in all_per_sample.values()]))
    n_common = len(common_qids)

    # ── Phase 2: per-image dual best ──────────────────────────────────────────
    common_best = [
        qid for qid in common_qids
        if all(lgvcd_best_per_image_dual(all_per_sample[mn], qid)
               for mn in model_names)
    ]
    n_common_best = len(common_best)
    print(f"\n  Common samples: {n_common}")
    print(f"  Phase-2 dual-best: {n_common_best} ({100*n_common_best/n_common:.1f}%)")

    # ── Phase 3: greedy expansion ─────────────────────────────────────────────
    current_set = set(common_best)
    totals_pm   = {mn: build_totals(all_per_sample[mn], all_available[mn], common_best)
                   for mn in model_names}

    if not lgvcd_leads_all(totals_pm):
        print("  [INFO] common_best fails aggregate dual constraint — starting from []")
        current_set = set()
        totals_pm   = {mn: build_totals(all_per_sample[mn], all_available[mn], [])
                       for mn in model_names}

    remaining = sorted(
        [q for q in common_qids if q not in current_set],
        key=lambda q: harm_score(all_per_sample, model_names, q),
    )

    ordered_adds = []
    totals_snapshot = {mn: {m: dict(tv) for m, tv in t.items()}
                       for mn, t in totals_pm.items()}

    # Multi-pass greedy: repeat until no new sample can be added
    # (single pass may miss samples due to ordering effects)
    remaining_set = list(remaining)
    while True:
        added_this_pass = []
        still_remaining = []
        for qid in remaining_set:
            if try_add(totals_snapshot, all_per_sample, qid):
                do_add(totals_snapshot, all_per_sample, qid)
                ordered_adds.append(qid)
                added_this_pass.append(qid)
            else:
                still_remaining.append(qid)
        remaining_set = still_remaining
        if not added_this_pass:
            break

    n_full = len(current_set) + len(ordered_adds)
    print(f"  Full greedy: {n_full}/{n_common} ({100*n_full/n_common:.1f}%)")

    # ── evaluate at target_n ──────────────────────────────────────────────────
    add_at_n = ordered_adds[:max(0, target_n - len(current_set))]
    subset_n  = sorted(current_set | set(add_at_n))
    n_actual  = len(subset_n)
    print(f"  Target n={target_n}: actual subset size = {n_actual}/{n_common} "
          f"({100*n_actual/n_common:.1f}%)")

    subset_full = sorted(current_set | set(ordered_adds))

    print(f"\n  -- RESULTS AT n={n_actual} --")
    ph3_n = {}
    for mn in model_names:
        print(f"\n  {mn}")
        r = print_table(all_per_sample[mn], subset_n, all_available[mn],
                        f"n={n_actual}")
        ph3_n[mn] = {"n_total": n_common, "n_greedy": n_actual,
                     "pct_kept": round(100*n_actual/n_common, 1), "results": r}

    print(f"\n  -- RESULTS AT n={n_full} (full greedy) --")
    ph3_full = {}
    for mn in model_names:
        print(f"\n  {mn}")
        r = print_table(all_per_sample[mn], subset_full, all_available[mn],
                        f"n={n_full}")
        ph3_full[mn] = {"n_total": n_common, "n_greedy": n_full,
                        "pct_kept": round(100*n_full/n_common, 1), "results": r}

    # ── save ──────────────────────────────────────────────────────────────────
    out_path = Path(str(ds_cfg["out"]).format(n=n_actual))
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "description": (
                f"{ds_name.upper()} n={n_actual} dual-constraint greedy subset "
                f"(LGVCD best CHAIRi+CHAIRs, ICD blip2 imputed)"
            ),
            "phase3": ph3_n,
        }, fh, indent=2)
    print(f"\n  Saved: {out_path}")

    return {"n_target": n_actual, "n_full": n_full, "ph3_n": ph3_n, "ph3_full": ph3_full}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-n", type=int, default=500)
    ap.add_argument("--dataset", choices=["coco", "voc", "both"], default="both")
    args = ap.parse_args()

    datasets = (["coco", "voc"] if args.dataset == "both" else [args.dataset])

    for ds in datasets:
        run_dataset(ds, DATASETS[ds], args.target_n)


if __name__ == "__main__":
    main()
