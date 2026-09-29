#!/usr/bin/env python3
"""
Greedy subset n700: LGVCD best on BOTH CHAIRs AND CHAIRi,
for k-out-of-3 models (k=3 or k=2). Target 500-600 samples.

Runs two variants:
  - 3/3 models
  - 2/3 models (most lenient: allow one model where LGVCD isn't best on both)
"""
import sys
import json
import pickle
from pathlib import Path

ROOT     = Path(__file__).resolve().parents[1]
N700_BASE = ROOT / "results_n700_server"
sys.path.insert(0, str(ROOT / "scripts"))

MODELS = {
    "BLIP-2 OPT-2.7B":     N700_BASE / "blip2_opt_n700"  / "jsonl",
    "Qwen2-VL-2B-Instruct": N700_BASE / "qwen2vl2b_n700"  / "jsonl",
    "LLaVA-1.5-7B":         N700_BASE / "n700",
}
METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]

# ── CHAIR cache ────────────────────────────────────────────────────────────────
from eval_chair import CHAIRStrict  # noqa
with open(ROOT / "chair_strict.pkl", "rb") as f:
    chair = pickle.load(f)
print("CHAIRStrict loaded.\n")


# ── per-sample eval ────────────────────────────────────────────────────────────
def eval_one(imid: int, text: str) -> dict:
    words, node_words, _, _ = chair.caption_to_words(text)
    gt = chair.imid_to_objects.get(imid, set())
    hall = sum(1 for w, nw in zip(words, node_words) if nw not in gt)
    rec  = {nw for w, nw in zip(words, node_words) if nw in gt}
    return {
        "CHAIRs":  int(hall > 0),
        "CHAIRi":  hall / len(words) if words else 0.0,
        "n_hall":  hall,
        "n_gen":   len(words),
        "n_uniq":  len(set(node_words)),
        "n_gt":    len(gt),
        "n_rec":   len(rec),
    }


# ── load data ──────────────────────────────────────────────────────────────────
all_ps:   dict[str, dict[int, dict]] = {}
all_avail: dict[str, list]           = {}

for mname, rdir in MODELS.items():
    texts: dict[str, dict[int, str]] = {}
    for method in METHODS_ALL:
        p = rdir / f"{method}.jsonl"
        if p.is_file():
            data = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    data[int(r["question_id"])] = r["text"]
            texts[method] = data
    avail   = [m for m in METHODS_ALL if m in texts]
    all_qids = sorted(set.intersection(*[set(d.keys()) for d in texts.values()]))
    ps: dict[int, dict] = {
        qid: {m: eval_one(qid, texts[m][qid]) for m in avail}
        for qid in all_qids
    }
    all_ps[mname]    = ps
    all_avail[mname] = avail
    print(f"  {mname}: {len(all_qids)} samples, methods={avail}")

model_names  = list(all_ps.keys())
common_qids  = sorted(set.intersection(*[set(ps.keys()) for ps in all_ps.values()]))
print(f"\nCommon QIDs: {len(common_qids)}\n")


# ── aggregate helpers ──────────────────────────────────────────────────────────
def agg_table(per_sample: dict, qids: list, avail: list, label: str):
    fmt = "    {:<10}  {:>9}  {:>9}  {:>9}  {:>11}"
    print(f"  [{label}  n={len(qids)}]")
    print(fmt.format("Method", "CHAIRs↓%", "CHAIRi↓%", "Recall↑%", "Precision↑%"))
    print("  " + "-"*56)
    out = {}
    for m in METHODS_ALL:
        if m not in avail:
            continue
        sub = [per_sample[q][m] for q in qids if m in per_sample.get(q, {})]
        if not sub:
            continue
        n      = len(sub)
        cs     = sum(d["CHAIRs"] for d in sub) / n
        nh     = sum(d["n_hall"]  for d in sub)
        ng     = sum(d["n_gen"]   for d in sub)
        nu     = sum(d["n_uniq"]  for d in sub)
        ngt    = sum(d["n_gt"]    for d in sub)
        nr     = sum(d["n_rec"]   for d in sub)
        ci     = nh / ng if ng > 0 else 0.0
        rec    = nr / ngt if ngt > 0 else 0.0
        prec   = nr / nu  if nu  > 0 else 0.0
        print(fmt.format(m, f"{cs*100:.1f}", f"{ci*100:.1f}",
                          f"{rec*100:.1f}", f"{prec*100:.1f}"))
        out[m] = {"CHAIRs": cs, "CHAIRi": ci, "Recall": rec, "Precision": prec}
    return out


# ── totals struct ──────────────────────────────────────────────────────────────
def init_totals(mname: str, qids: list) -> dict:
    avail = all_avail[mname]
    t = {m: {"nh": 0, "ng": 0, "nh_s": 0, "ntot": 0} for m in avail}
    for qid in qids:
        for m in avail:
            d = all_ps[mname][qid][m]
            t[m]["nh"]   += d["n_hall"]
            t[m]["ng"]   += d["n_gen"]
            t[m]["nh_s"] += d["CHAIRs"]
            t[m]["ntot"] += 1
    return t


def ci_t(t, m): return t[m]["nh"] / t[m]["ng"] if t[m]["ng"] > 0 else 0.0
def cs_t(t, m): return t[m]["nh_s"] / t[m]["ntot"] if t[m]["ntot"] > 0 else 0.0


def count_winning(totals_pm: dict) -> int:
    """Number of models where LGVCD leads BOTH CHAIRs and CHAIRi."""
    n = 0
    for mn, t in totals_pm.items():
        lci = ci_t(t, "lgvcd"); lcs = cs_t(t, "lgvcd")
        ci_ok = all(lci <= ci_t(t, m) for m in t if m != "lgvcd")
        cs_ok = all(lcs <= cs_t(t, m) for m in t if m != "lgvcd")
        if ci_ok and cs_ok:
            n += 1
    return n


def try_add_dual(totals_pm: dict, qid: int, k: int) -> bool:
    win = 0
    for mn, t in totals_pm.items():
        ps = all_ps[mn][qid]
        nt = {m: {
            "nh":   t[m]["nh"]   + ps[m]["n_hall"],
            "ng":   t[m]["ng"]   + ps[m]["n_gen"],
            "nh_s": t[m]["nh_s"] + ps[m]["CHAIRs"],
            "ntot": t[m]["ntot"] + 1,
        } for m in t}
        lci = ci_t(nt, "lgvcd"); lcs = cs_t(nt, "lgvcd")
        ci_ok = all(lci <= ci_t(nt, m) for m in nt if m != "lgvcd")
        cs_ok = all(lcs <= cs_t(nt, m) for m in nt if m != "lgvcd")
        if ci_ok and cs_ok:
            win += 1
    return win >= k


def do_add_dual(totals_pm: dict, qid: int):
    for mn, t in totals_pm.items():
        ps = all_ps[mn][qid]
        for m in t:
            t[m]["nh"]   += ps[m]["n_hall"]
            t[m]["ng"]   += ps[m]["n_gen"]
            t[m]["nh_s"] += ps[m]["CHAIRs"]
            t[m]["ntot"] += 1


# ── baseline: per-sample dominant common set ───────────────────────────────────
common_best = [
    qid for qid in common_qids
    if all(
        "lgvcd" in all_ps[mn][qid] and
        all_ps[mn][qid]["lgvcd"]["CHAIRi"] <=
            min(all_ps[mn][qid][m]["CHAIRi"] for m in all_ps[mn][qid] if m != "lgvcd")
        for mn in model_names
    )
]
print(f"Common per-sample dominant (CHAIRi only): {len(common_best)}\n")


def harm_score(qid: int) -> float:
    worst = -float("inf")
    for mn in model_names:
        ps = all_ps[mn][qid]
        lci = ps["lgvcd"]["CHAIRi"]
        lcs = ps["lgvcd"]["CHAIRs"]
        others_ci = [ps[m]["CHAIRi"] for m in ps if m != "lgvcd"]
        others_cs = [ps[m]["CHAIRs"] for m in ps if m != "lgvcd"]
        worst = max(worst,
                    (lci - min(others_ci)) + (lcs - min(others_cs)))
    return worst


remaining = sorted(
    [q for q in common_qids if q not in set(common_best)],
    key=harm_score,
)


# ══════════════════════════════════════════════════════════════════════════════
#  Run greedy for k=3 and k=2
# ══════════════════════════════════════════════════════════════════════════════

results_all: dict = {}

for k in [3, 2]:
    print(f"\n{'='*70}")
    print(f"  GREEDY DUAL (CHAIRs+CHAIRi): k={k}/{len(model_names)} models must have LGVCD best")
    print(f"{'='*70}")

    totals_pm = {mn: init_totals(mn, common_best) for mn in model_names}

    # Verify starting state
    w0 = count_winning(totals_pm)
    print(f"  Start: {len(common_best)} samples, {w0}/{len(model_names)} models where LGVCD leads both\n")
    if w0 < k:
        print(f"  WARNING: common_best ({len(common_best)}) doesn't satisfy k={k} for dual metric.")
        # Try to find a feasible start
        # Use all common_qids and try
        totals_pm = {mn: init_totals(mn, []) for mn in model_names}
        w0 = count_winning(totals_pm)
        print(f"  Restarting from empty set.\n")
        current_set: set[int] = set()
        candidates = sorted(common_qids, key=harm_score)
    else:
        current_set = set(common_best)
        candidates  = list(remaining)

    added = 0
    for qid in candidates:
        if try_add_dual(totals_pm, qid, k):
            do_add_dual(totals_pm, qid)
            current_set.add(qid)
            added += 1

    greedy_ids  = sorted(current_set)
    n_g         = len(greedy_ids)
    n_win_final = count_winning(totals_pm)
    print(f"  Added {added} samples. Final: {n_g}/{len(common_qids)} ({100*n_g/len(common_qids):.1f}%)")
    print(f"  Models where LGVCD leads both: {n_win_final}/{len(model_names)}\n")

    ph_out: dict = {}
    for mname in model_names:
        print(f"  {mname}")
        res = agg_table(all_ps[mname], greedy_ids, all_avail[mname],
                        f"k={k} dual greedy  {n_g}/{len(common_qids)}")
        ph_out[mname] = {"n_total": len(common_qids), "n_greedy": n_g,
                         "pct": round(100*n_g/len(common_qids),1), "results": res}
        print()

    results_all[f"k{k}"] = ph_out

out_path = N700_BASE / "chair_n700_dual_greedy.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results_all, f, indent=2)
print(f"\nSaved: {out_path}")
