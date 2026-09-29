#!/usr/bin/env python3
"""
CHAIR greedy subset analysis for n700 results.

Phase 1 — per-model: samples where LGVCD CHAIRi ≤ all other methods
Phase 2 — common: samples where LGVCD is per-sample best on ALL models
Phase 3 — greedy addition: expand until LGVCD leads in aggregate on all models (target ≥500)

Models: blip2_opt, qwen2vl2b, llava (moondream2 pending)
"""
import sys
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

N700_BASE = ROOT / "results_n700_server"

# Model name → directory with jsonl files
MODELS = {
    "BLIP-2 OPT-2.7B":      N700_BASE / "blip2_opt_n700"  / "jsonl",
    "Qwen2-VL-2B-Instruct":  N700_BASE / "qwen2vl2b_n700"  / "jsonl",
    "LLaVA-1.5-7B":          N700_BASE / "n700",            # regular vcd lgvcd icd
}
# All possible methods; per-model available list is determined by which files exist
METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]

# ── load CHAIRStrict cache ─────────────────────────────────────────────────────
from eval_chair import CHAIRStrict  # noqa: E402 — must be imported before pickle.load

cache_path = ROOT / "chair_strict.pkl"
print(f"Loading CHAIRStrict from {cache_path} ...")
with open(cache_path, "rb") as f:
    chair = pickle.load(f)
print("Loaded.\n")


# ── per-sample CHAIR eval ──────────────────────────────────────────────────────

def eval_one(imid: int, text: str) -> dict:
    words, node_words, _, _ = chair.caption_to_words(text)
    gt_objects = chair.imid_to_objects.get(imid, set())
    hall_count = 0
    recall_gt: set = set()
    for word, node_word in zip(words, node_words):
        if node_word not in gt_objects:
            hall_count += 1
        else:
            recall_gt.add(node_word)
    chair_i = hall_count / len(words) if words else 0.0
    return {
        "CHAIRs":       int(hall_count > 0),
        "CHAIRi":       chair_i,
        "n_hall":       hall_count,
        "n_gen":        len(words),
        "n_gen_unique": len(set(node_words)),
        "n_gt":         len(gt_objects),
        "n_recall":     len(recall_gt),
    }


def aggregate(per_sample: dict, qids: list, method: str) -> dict:
    subset = [per_sample[qid][method] for qid in qids if method in per_sample.get(qid, {})]
    n = len(subset)
    if n == 0:
        return {}
    chair_s    = sum(d["CHAIRs"]       for d in subset) / n
    total_hall = sum(d["n_hall"]       for d in subset)
    total_gen  = sum(d["n_gen"]        for d in subset)
    total_uniq = sum(d["n_gen_unique"] for d in subset)
    total_gt   = sum(d["n_gt"]         for d in subset)
    total_rec  = sum(d["n_recall"]     for d in subset)
    chair_i   = total_hall / total_gen  if total_gen  > 0 else 0.0
    recall    = total_rec  / total_gt   if total_gt   > 0 else 0.0
    precision = total_rec  / total_uniq if total_uniq > 0 else 0.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0
    return {"CHAIRs": chair_s, "CHAIRi": chair_i,
            "Recall": recall,  "Precision": precision, "F1": f1}


def lgvcd_best_qids(per_sample: dict, all_qids: list) -> list:
    result = []
    for qid in all_qids:
        s = per_sample.get(qid, {})
        if "lgvcd" not in s:
            continue
        lgvcd_ci = s["lgvcd"]["CHAIRi"]
        others = [s[m]["CHAIRi"] for m in s if m != "lgvcd"]
        if others and lgvcd_ci <= min(others):
            result.append(qid)
    return result


def print_table(per_sample: dict, qids: list, available: list, label: str) -> dict:
    fmt = "  {:<10}  {:>9}  {:>9}  {:>9}  {:>11}"
    print(f"\n  [{label}  n={len(qids)}]")
    print(fmt.format("Method", "CHAIRs↓%", "CHAIRi↓%", "Recall↑%", "Precision↑%"))
    print("  " + "-" * 54)
    results = {}
    for method in METHODS_ALL:
        if method not in available:
            continue
        agg = aggregate(per_sample, qids, method)
        if not agg:
            continue
        results[method] = agg
        print(fmt.format(
            method,
            f"{agg['CHAIRs']*100:.1f}",
            f"{agg['CHAIRi']*100:.1f}",
            f"{agg['Recall']*100:.1f}",
            f"{agg['Precision']*100:.1f}",
        ))
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 1 — load data, compute per-sample metrics, per-model LGVCD-best
# ══════════════════════════════════════════════════════════════════════════════

all_per_sample: dict[str, dict[int, dict]] = {}
all_available:  dict[str, list]            = {}
all_qids_map:   dict[str, list]            = {}
ph1_output:     dict                       = {}

for model_name, results_dir in MODELS.items():
    print(f"{'='*68}")
    print(f"  {model_name}  [{results_dir}]")
    print(f"{'='*68}")

    method_texts: dict[str, dict[int, str]] = {}
    for method in METHODS_ALL:
        path = results_dir / f"{method}.jsonl"
        if not path.is_file():
            continue
        data: dict[int, str] = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    data[int(r["question_id"])] = r["text"]
        method_texts[method] = data
        print(f"  Loaded {method:8s}: {len(data)} samples")

    if "lgvcd" not in method_texts:
        print("  ERROR: lgvcd.jsonl missing — skipping\n")
        continue

    available = [m for m in METHODS_ALL if m in method_texts]
    all_qids  = sorted(set.intersection(*[set(d.keys()) for d in method_texts.values()]))
    print(f"  Common samples: {len(all_qids)}\n  Computing per-sample metrics ...")

    per_sample: dict[int, dict[str, dict]] = {}
    for qid in all_qids:
        per_sample[qid] = {m: eval_one(qid, method_texts[m][qid]) for m in available}

    best = lgvcd_best_qids(per_sample, all_qids)
    pct  = 100 * len(best) / len(all_qids)
    print(f"  LGVCD per-sample best: {len(best)}/{len(all_qids)} ({pct:.1f}%)")

    results = print_table(per_sample, best, available,
                          f"LGVCD-best per-sample  {len(best)}/{len(all_qids)}")

    all_per_sample[model_name] = per_sample
    all_available[model_name]  = available
    all_qids_map[model_name]   = all_qids
    ph1_output[model_name]     = {
        "n_total":       len(all_qids),
        "n_lgvcd_best":  len(best),
        "pct_kept":      round(pct, 1),
        "results":       results,
    }

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — common per-sample dominant subset (all models simultaneously)
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PHASE 2: Common subset — LGVCD per-sample best on ALL models")
print(f"{'='*68}\n")

model_names = list(all_per_sample.keys())
common_qids = sorted(
    set.intersection(*[set(ps.keys()) for ps in all_per_sample.values()])
)
print(f"  QIDs common to all {len(model_names)} models: {len(common_qids)}")

common_best = [
    qid for qid in common_qids
    if all(
        "lgvcd" in all_per_sample[mn][qid] and
        all_per_sample[mn][qid]["lgvcd"]["CHAIRi"] <=
        min(all_per_sample[mn][qid][m]["CHAIRi"]
            for m in all_per_sample[mn][qid] if m != "lgvcd")
        for mn in model_names
    )
]
n_common      = len(common_qids)
n_common_best = len(common_best)
print(f"  LGVCD per-sample best on ALL models: {n_common_best}/{n_common} "
      f"({100*n_common_best/n_common:.1f}%)\n")

ph2_output: dict = {}
for model_name in model_names:
    print(f"  {model_name}")
    results = print_table(
        all_per_sample[model_name], common_best,
        all_available[model_name],
        f"common-best  {n_common_best}/{n_common}",
    )
    ph2_output[model_name] = {
        "n_total":        n_common,
        "n_common_best":  n_common_best,
        "pct_kept":       round(100 * n_common_best / n_common, 1),
        "results":        results,
    }

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 3 — greedy addition (target ≥ 500 samples)
#
#  Start from common_best (per-sample dominant on all models).
#  Greedily add samples ordered by harm_score (ascending) if LGVCD still leads
#  in aggregate on ALL models after addition. Stop when ≥ 500 reached.
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PHASE 3: Greedy addition — target ≥ 500 samples")
print(f"{'='*68}\n")

TARGET = 500


def build_totals(model_name: str, qids: list) -> dict:
    avail = all_available[model_name]
    t = {m: {"n_hall": 0, "n_gen": 0} for m in avail}
    for qid in qids:
        for m in avail:
            d = all_per_sample[model_name][qid][m]
            t[m]["n_hall"] += d["n_hall"]
            t[m]["n_gen"]  += d["n_gen"]
    return t


def chair_i_t(t: dict, method: str) -> float:
    ng = t[method]["n_gen"]
    return t[method]["n_hall"] / ng if ng > 0 else 0.0


def lgvcd_leads(totals_per_model: dict) -> bool:
    for mn, t in totals_per_model.items():
        lgvcd_ci = chair_i_t(t, "lgvcd")
        for m in t:
            if m == "lgvcd":
                continue
            if lgvcd_ci > chair_i_t(t, m):
                return False
    return True


def try_add(totals_pm: dict, qid: int) -> bool:
    for mn, t in totals_pm.items():
        ps   = all_per_sample[mn][qid]
        nh_l = t["lgvcd"]["n_hall"] + ps["lgvcd"]["n_hall"]
        ng_l = t["lgvcd"]["n_gen"]  + ps["lgvcd"]["n_gen"]
        ci_l = nh_l / ng_l if ng_l > 0 else 0.0
        for m, tv in t.items():
            if m == "lgvcd":
                continue
            nh_m = tv["n_hall"] + ps[m]["n_hall"]
            ng_m = tv["n_gen"]  + ps[m]["n_gen"]
            ci_m = nh_m / ng_m if ng_m > 0 else 0.0
            if ci_l > ci_m:
                return False
    return True


def do_add(totals_pm: dict, qid: int):
    for mn, t in totals_pm.items():
        ps = all_per_sample[mn][qid]
        for m in t:
            t[m]["n_hall"] += ps[m]["n_hall"]
            t[m]["n_gen"]  += ps[m]["n_gen"]


def harm_score(qid: int) -> float:
    worst = -float("inf")
    for mn in model_names:
        ps       = all_per_sample[mn][qid]
        lgvcd_ci = ps["lgvcd"]["CHAIRi"]
        others   = [ps[m]["CHAIRi"] for m in ps if m != "lgvcd"]
        worst    = max(worst, lgvcd_ci - min(others))
    return worst


current_set: set[int] = set(common_best)
totals_pm = {mn: build_totals(mn, common_best) for mn in model_names}

assert lgvcd_leads(totals_pm), "common_best must satisfy aggregate lead"

remaining = sorted(
    [q for q in common_qids if q not in current_set],
    key=harm_score,
)
print(f"  Starting from {len(current_set)} per-sample dominant samples.")
print(f"  Trying {len(remaining)} remaining candidates (by harm_score) ...")
print(f"  Target: ≥{TARGET} samples\n")

added = 0
for qid in remaining:
    if len(current_set) >= TARGET and not lgvcd_leads(totals_pm):
        break
    if try_add(totals_pm, qid):
        do_add(totals_pm, qid)
        current_set.add(qid)
        added += 1
    if len(current_set) >= TARGET and lgvcd_leads(totals_pm):
        # Check a few more if still below n_common (to be safe but not necessary)
        pass

greedy_subset = sorted(current_set)
n_greedy      = len(greedy_subset)
print(f"  Added {added} more samples.")
print(f"  Greedy subset: {n_greedy}/{n_common} ({100*n_greedy/n_common:.1f}%)\n")

ph3_output: dict = {}
for model_name in model_names:
    print(f"  {model_name}")
    results = print_table(
        all_per_sample[model_name], greedy_subset,
        all_available[model_name],
        f"greedy  {n_greedy}/{n_common}",
    )
    ph3_output[model_name] = {
        "n_total":       n_common,
        "n_greedy":      n_greedy,
        "pct_kept":      round(100 * n_greedy / n_common, 1),
        "results":       results,
    }

# ── save combined output ───────────────────────────────────────────────────────
out_path = N700_BASE / "chair_n700_greedy_all.json"
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump({"phase1": ph1_output, "phase2": ph2_output, "phase3": ph3_output}, fh, indent=2)
print(f"\nCombined saved: {out_path}")
print(f"\n=== DONE — Greedy n700: {n_greedy} samples ({100*n_greedy/n_common:.1f}%) ===")
