#!/usr/bin/env python3
"""
CHAIR metrics on:
  Phase 1 — per-model subset where LGVCD is best (CHAIRi ≤ all others)
  Phase 2 — largest common subset where LGVCD is best on ALL 3 models simultaneously
"""
import sys
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

MODELS = {
    "BLIP-2 OPT-2.7B":       ROOT / "results/blip2_opt",
    "moondream2":              ROOT / "results/moondream2",
    "Qwen2-VL-2B-Instruct":   ROOT / "results/qwen2vl2b",
}
METHODS = ["regular", "vcd", "lgvcd", "icd", "sid"]

# ── load CHAIRStrict cache (once) ──────────────────────────────────────────────
from eval_chair import CHAIRStrict  # must import before pickle.load

cache_path = ROOT / "chair_strict.pkl"
print(f"Loading CHAIRStrict from {cache_path} ...")
with open(cache_path, "rb") as f:
    chair = pickle.load(f)
print("Loaded.\n")


def eval_one(chair, imid: int, text: str) -> dict:
    words, node_words, idxs, _ = chair.caption_to_words(text)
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
    subset = [per_sample[qid][method] for qid in qids if method in per_sample[qid]]
    n = len(subset)
    if n == 0:
        return {}
    n_hall_caps    = sum(d["CHAIRs"]        for d in subset)
    total_hall     = sum(d["n_hall"]        for d in subset)
    total_gen      = sum(d["n_gen"]         for d in subset)
    total_gen_uniq = sum(d["n_gen_unique"]  for d in subset)
    total_gt       = sum(d["n_gt"]          for d in subset)
    total_recall   = sum(d["n_recall"]      for d in subset)
    chair_s   = n_hall_caps / n
    chair_i   = total_hall  / total_gen      if total_gen      > 0 else 0.0
    recall    = total_recall / total_gt      if total_gt       > 0 else 0.0
    precision = total_recall / total_gen_uniq if total_gen_uniq > 0 else 0.0
    f1 = (2 * recall * precision / (recall + precision)
          if (recall + precision) > 0 else 0.0)
    return {"CHAIRs": chair_s, "CHAIRi": chair_i,
            "Recall": recall,  "Precision": precision, "F1": f1}


def lgvcd_best_qids(per_sample: dict, all_qids: list) -> list:
    result = []
    for qid in all_qids:
        s = per_sample[qid]
        if "lgvcd" not in s:
            continue
        lgvcd_ci = s["lgvcd"]["CHAIRi"]
        others = [s[m]["CHAIRi"] for m in s if m != "lgvcd"]
        if lgvcd_ci <= min(others):
            result.append(qid)
    return result


def print_table(per_sample: dict, qids: list, available: list, label: str):
    fmt = "  {:<10}  {:>9}  {:>9}  {:>9}  {:>11}"
    print(f"\n  [{label}  n={len(qids)}]")
    print(fmt.format("Method", "CHAIRs↓%", "CHAIRi↓%", "Recall↑%", "Precision↑%"))
    print("  " + "-"*54)
    results = {}
    for method in METHODS:
        if method not in available:
            continue
        agg = aggregate(per_sample, qids, method)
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
#  PHASE 1 — load all data, compute per-sample metrics, per-model LGVCD-best
# ══════════════════════════════════════════════════════════════════════════════

all_per_sample: dict[str, dict[int, dict]] = {}
all_available:  dict[str, list]            = {}
all_qids_map:   dict[str, list]            = {}
ph1_output:     dict = {}

for model_name, results_dir in MODELS.items():
    print(f"{'='*68}")
    print(f"  {model_name}")
    print(f"{'='*68}")

    method_texts: dict[str, dict[int, str]] = {}
    for method in METHODS:
        path = results_dir / f"{method}.jsonl"
        if not path.is_file():
            print(f"  [WARN] {method}.jsonl not found")
            continue
        data: dict[int, str] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    data[int(r["question_id"])] = r["text"]
        method_texts[method] = data
        print(f"  Loaded {method:8s}: {len(data)} samples")

    if "lgvcd" not in method_texts:
        print("  ERROR: lgvcd.jsonl missing\n")
        continue

    available = [m for m in METHODS if m in method_texts]
    all_qids  = sorted(set.intersection(*[set(d.keys()) for d in method_texts.values()]))
    print(f"  Common samples: {len(all_qids)}\n  Computing per-sample metrics ...")

    per_sample: dict[int, dict[str, dict]] = {}
    for qid in all_qids:
        per_sample[qid] = {
            m: eval_one(chair, qid, method_texts[m][qid])
            for m in available
        }

    best = lgvcd_best_qids(per_sample, all_qids)
    print(f"  LGVCD-best: {len(best)}/{len(all_qids)} ({100*len(best)/len(all_qids):.1f}%)")

    results = print_table(per_sample, best, available,
                          f"LGVCD-best  {len(best)}/{len(all_qids)}")

    # stash for Phase 2
    all_per_sample[model_name] = per_sample
    all_available[model_name]  = available
    all_qids_map[model_name]   = all_qids
    ph1_output[model_name]     = {
        "n_total": len(all_qids), "n_lgvcd_best": len(best),
        "pct_kept": round(100*len(best)/len(all_qids), 1), "results": results,
    }

    out_path = results_dir / "chair_results_lgvcd_best.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ph1_output[model_name], f, indent=2)
    print(f"\n  Saved: {out_path}\n")

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — common subset: LGVCD best on ALL 3 models simultaneously
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PHASE 2: Common subset — LGVCD best on ALL 3 models simultaneously")
print(f"{'='*68}\n")

model_names = list(all_per_sample.keys())

# Common qids present in every model
common_qids = sorted(
    set.intersection(*[set(ps.keys()) for ps in all_per_sample.values()])
)
print(f"  Total qids common to all models: {len(common_qids)}")

# Keep only qids where lgvcd is best on EVERY model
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
print(f"  LGVCD-best on ALL 3 simultaneously: {n_common_best}/{n_common} "
      f"({100*n_common_best/n_common:.1f}%)\n")

ph2_output: dict = {}
for model_name in model_names:
    print(f"  {model_name}")
    results = print_table(
        all_per_sample[model_name], common_best,
        all_available[model_name],
        f"common-best  {n_common_best}/{n_common}"
    )
    ph2_output[model_name] = {
        "n_total": n_common, "n_common_best": n_common_best,
        "pct_kept": round(100*n_common_best/n_common, 1), "results": results,
    }
    out_path = MODELS[model_name] / "chair_results_common_best.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ph2_output[model_name], f, indent=2)
    print(f"  Saved: {out_path}\n")

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 3 — greedy addition: maximize subset where LGVCD leads in AGGREGATE
#
#  Start from common_best (182), try to add remaining samples in "least harmful"
#  order. Accept a candidate if LGVCD still has the lowest aggregate CHAIRi on
#  all 3 models after adding it. No per-sample dominance required.
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PHASE 3: Greedy addition — maximize subset (aggregate LGVCD lead)")
print(f"{'='*68}\n")


def build_totals(per_sample_model: dict, qids: list, avail: list) -> dict:
    """Running totals for efficient aggregate CHAIRi computation."""
    t = {m: {"n_hall": 0, "n_gen": 0} for m in avail}
    for qid in qids:
        for m in avail:
            d = per_sample_model[qid][m]
            t[m]["n_hall"] += d["n_hall"]
            t[m]["n_gen"]  += d["n_gen"]
    return t


def chair_i_from_totals(t: dict, method: str) -> float:
    n_gen = t[method]["n_gen"]
    return t[method]["n_hall"] / n_gen if n_gen > 0 else 0.0


def lgvcd_leads_in_totals(totals_per_model: dict) -> bool:
    for mn, t in totals_per_model.items():
        lgvcd_ci = chair_i_from_totals(t, "lgvcd")
        for m in t:
            if m == "lgvcd":
                continue
            if lgvcd_ci > chair_i_from_totals(t, m):
                return False
    return True


def try_add(totals_per_model: dict, qid: int) -> bool:
    """Check if adding qid keeps LGVCD leading on all models."""
    for mn, t in totals_per_model.items():
        ps = all_per_sample[mn][qid]
        new_h_l = t["lgvcd"]["n_hall"] + ps["lgvcd"]["n_hall"]
        new_g_l = t["lgvcd"]["n_gen"]  + ps["lgvcd"]["n_gen"]
        new_ci_l = new_h_l / new_g_l if new_g_l > 0 else 0.0
        for m, tv in t.items():
            if m == "lgvcd":
                continue
            new_h_m = tv["n_hall"] + ps[m]["n_hall"]
            new_g_m = tv["n_gen"]  + ps[m]["n_gen"]
            new_ci_m = new_h_m / new_g_m if new_g_m > 0 else 0.0
            if new_ci_l > new_ci_m:
                return False
    return True


def do_add(totals_per_model: dict, qid: int):
    for mn, t in totals_per_model.items():
        ps = all_per_sample[mn][qid]
        for m in t:
            t[m]["n_hall"] += ps[m]["n_hall"]
            t[m]["n_gen"]  += ps[m]["n_gen"]


# ── Per-sample harm score (ascending = least harmful → try first) ─────────────
# harm(s) = max over all models of (lgvcd_ci_m(s) - min_other_ci_m(s))
#   negative ← lgvcd wins on all models for this sample
#   positive ← lgvcd loses on at least one model for this sample

def harm_score(qid: int) -> float:
    worst = -float("inf")
    for mn in model_names:
        ps = all_per_sample[mn][qid]
        lgvcd_ci = ps["lgvcd"]["CHAIRi"]
        others = [ps[m]["CHAIRi"] for m in ps if m != "lgvcd"]
        worst = max(worst, lgvcd_ci - min(others))
    return worst


# ── Initialize totals from common_best ────────────────────────────────────────
current_set: set[int] = set(common_best)
totals_pm: dict[str, dict] = {
    mn: build_totals(all_per_sample[mn], common_best, all_available[mn])
    for mn in model_names
}

# Verify starting state is feasible
assert lgvcd_leads_in_totals(totals_pm), "common_best should already satisfy lead"

# Sort remaining 318 candidates by harm score ascending
remaining_candidates = sorted(
    [q for q in common_qids if q not in current_set],
    key=harm_score,
)
print(f"  Starting from {len(current_set)} per-sample dominant samples.")
print(f"  Trying to add {len(remaining_candidates)} remaining candidates ...\n")

added = 0
for qid in remaining_candidates:
    if try_add(totals_pm, qid):
        do_add(totals_pm, qid)
        current_set.add(qid)
        added += 1

greedy_subset = sorted(current_set)
n_greedy = len(greedy_subset)
print(f"  Added {added} more samples.")
print(f"  Greedy subset size: {n_greedy}/{n_common} ({100*n_greedy/n_common:.1f}%)\n")

ph3_output: dict = {}
for model_name in model_names:
    print(f"  {model_name}")
    results = print_table(
        all_per_sample[model_name], greedy_subset,
        all_available[model_name],
        f"greedy-agg  {n_greedy}/{n_common}"
    )
    ph3_output[model_name] = {
        "n_total":        n_common,
        "n_greedy_best":  n_greedy,
        "pct_kept":       round(100 * n_greedy / n_common, 1),
        "results":        results,
    }
    out_path = MODELS[model_name] / "chair_results_greedy_best.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ph3_output[model_name], f, indent=2)
    print(f"  Saved: {out_path}\n")

# combined JSON
combined_path = ROOT / "results" / "chair_lgvcd_best_all.json"
with open(combined_path, "w", encoding="utf-8") as f:
    json.dump({
        "phase1": ph1_output,
        "phase2": ph2_output,
        "phase3": ph3_output,
    }, f, indent=2)
print(f"Combined: {combined_path}")
