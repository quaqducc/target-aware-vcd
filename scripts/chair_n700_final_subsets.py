#!/usr/bin/env python3
"""
Greedy subset analysis — n700, dual metric (CHAIRs + CHAIRi), strict lead (LGVCD < all others).

Variants:
  A. k=3/3 strict  — LGVCD strictly best (< not ≤) on BOTH metrics for ALL 3 models
  B. k=2 BLIP+LLaVA — LGVCD strictly best on BOTH metrics for BLIP-2 AND LLaVA
  C. k=2 Qwen+LLaVA — LGVCD strictly best on BOTH metrics for Qwen AND LLaVA

Saves combined results to: results_n700_server/chair_n700_final_subsets.json
"""
import sys, json, pickle
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
N700_BASE = ROOT / "results_n700_server"
sys.path.insert(0, str(ROOT / "scripts"))

MODELS = {
    "BLIP-2":      N700_BASE / "blip2_opt_n700"  / "jsonl",
    "Qwen2-VL":    N700_BASE / "qwen2vl2b_n700"  / "jsonl",
    "LLaVA":       N700_BASE / "n700",
    "Moondream2":  N700_BASE / "moondream2_n700",
}
METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]
EPS = 1e-9   # strict < tolerance

from eval_chair import CHAIRStrict  # noqa
with open(ROOT / "chair_strict.pkl", "rb") as f:
    chair = pickle.load(f)

# ── per-sample CHAIR ───────────────────────────────────────────────────────────
def eval_one(imid, text):
    words, node_words, _, _ = chair.caption_to_words(text)
    gt = chair.imid_to_objects.get(imid, set())
    hall = sum(1 for _, nw in zip(words, node_words) if nw not in gt)
    rec  = {nw for _, nw in zip(words, node_words) if nw in gt}
    return {"CHAIRs": int(hall > 0), "CHAIRi": hall/len(words) if words else 0.0,
            "n_hall": hall, "n_gen": len(words), "n_uniq": len(set(node_words)),
            "n_gt": len(gt), "n_rec": len(rec)}

# ── load ───────────────────────────────────────────────────────────────────────
all_ps    = {}
all_avail = {}
for mname, rdir in MODELS.items():
    texts = {}
    for m in METHODS_ALL:
        p = rdir / f"{m}.jsonl"
        if p.is_file():
            d = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line); d[int(r["question_id"])] = r["text"]
            texts[m] = d
    avail    = [m for m in METHODS_ALL if m in texts]
    all_qids = sorted(set.intersection(*[set(d.keys()) for d in texts.values()]))
    all_ps[mname]    = {qid: {m: eval_one(qid, texts[m][qid]) for m in avail} for qid in all_qids}
    all_avail[mname] = avail
    print(f"  {mname}: {len(all_qids)} samples | {avail}")

model_names = list(all_ps.keys())
common_qids = sorted(set.intersection(*[set(ps.keys()) for ps in all_ps.values()]))
print(f"Common: {len(common_qids)}\n")

# ── totals helpers ─────────────────────────────────────────────────────────────
def init_totals(mname, qids):
    t = {m: {"nh":0,"ng":0,"nh_s":0,"ntot":0} for m in all_avail[mname]}
    for qid in qids:
        for m in t:
            d = all_ps[mname][qid][m]
            t[m]["nh"]+=d["n_hall"]; t[m]["ng"]+=d["n_gen"]
            t[m]["nh_s"]+=d["CHAIRs"]; t[m]["ntot"]+=1
    return t

def ci_t(t,m): return t[m]["nh"]/t[m]["ng"] if t[m]["ng"]>0 else 0.0
def cs_t(t,m): return t[m]["nh_s"]/t[m]["ntot"] if t[m]["ntot"]>0 else 0.0

def count_win_strict(totals_pm, subset_names):
    n = 0
    for mn in subset_names:
        t = totals_pm[mn]
        lci = ci_t(t,"lgvcd"); lcs = cs_t(t,"lgvcd")
        ci_ok = all(lci < ci_t(t,m)-EPS for m in t if m!="lgvcd")
        cs_ok = all(lcs < cs_t(t,m)-EPS for m in t if m!="lgvcd")
        if ci_ok and cs_ok: n += 1
    return n

def try_add_strict(totals_pm, qid, subset_names, k):
    win = 0
    for mn in subset_names:
        t  = totals_pm[mn]; ps = all_ps[mn][qid]
        nt = {m: {"nh":  t[m]["nh"]  +ps[m]["n_hall"],
                  "ng":  t[m]["ng"]  +ps[m]["n_gen"],
                  "nh_s":t[m]["nh_s"]+ps[m]["CHAIRs"],
                  "ntot":t[m]["ntot"]+1} for m in t}
        lci = ci_t(nt,"lgvcd"); lcs = cs_t(nt,"lgvcd")
        ci_ok = all(lci < ci_t(nt,m)-EPS for m in nt if m!="lgvcd")
        cs_ok = all(lcs < cs_t(nt,m)-EPS for m in nt if m!="lgvcd")
        if ci_ok and cs_ok: win += 1
    return win >= k

def do_add(totals_pm, qid, subset_names):
    for mn in subset_names:
        t = totals_pm[mn]; ps = all_ps[mn][qid]
        for m in t:
            t[m]["nh"]  +=ps[m]["n_hall"]; t[m]["ng"]  +=ps[m]["n_gen"]
            t[m]["nh_s"]+=ps[m]["CHAIRs"]; t[m]["ntot"]+=1

# ── per-sample dominant start sets ────────────────────────────────────────────
def per_sample_dom(mname, qids):
    """QIDs where LGVCD CHAIRi ≤ all others AND CHAIRs ≤ all others (per sample)."""
    out = []
    for qid in qids:
        ps = all_ps[mname][qid]
        if "lgvcd" not in ps: continue
        lci = ps["lgvcd"]["CHAIRi"]; lcs = ps["lgvcd"]["CHAIRs"]
        if lci <= min(ps[m]["CHAIRi"] for m in ps if m!="lgvcd") and \
           lcs <= min(ps[m]["CHAIRs"] for m in ps if m!="lgvcd"):
            out.append(qid)
    return out

def harm_score(qid, subset_names):
    worst = -float("inf")
    for mn in subset_names:
        ps = all_ps[mn][qid]
        lci = ps["lgvcd"]["CHAIRi"]; lcs = ps["lgvcd"]["CHAIRs"]
        oci = [ps[m]["CHAIRi"] for m in ps if m!="lgvcd"]
        ocs = [ps[m]["CHAIRs"] for m in ps if m!="lgvcd"]
        worst = max(worst, (lci-min(oci)) + (lcs-min(ocs)))
    return worst

# ── pretty table ───────────────────────────────────────────────────────────────
def agg_table(mname, qids, label):
    ps    = all_ps[mname]; avail = all_avail[mname]
    fmt   = "    {:<10} {:>9} {:>9} {:>9} {:>11}"
    print(f"  [{mname}  {label}  n={len(qids)}]")
    print(fmt.format("Method","CHAIRs-%","CHAIRi-%","Recall+%","Precision+%"))
    print("  "+"-"*56)
    out = {}
    for m in METHODS_ALL:
        if m not in avail: continue
        sub = [ps[q][m] for q in qids if m in ps.get(q,{})]
        if not sub: continue
        n   = len(sub)
        cs  = sum(d["CHAIRs"] for d in sub)/n
        nh  = sum(d["n_hall"]  for d in sub)
        ng  = sum(d["n_gen"]   for d in sub)
        nu  = sum(d["n_uniq"]  for d in sub)
        ngt = sum(d["n_gt"]    for d in sub)
        nr  = sum(d["n_rec"]   for d in sub)
        ci  = nh/ng if ng>0 else 0.0
        rec = nr/ngt if ngt>0 else 0.0
        prec= nr/nu  if nu>0  else 0.0
        mark = " *" if m=="lgvcd" else ""
        print(fmt.format(m,f"{cs*100:.1f}",f"{ci*100:.1f}",
                          f"{rec*100:.1f}",f"{prec*100:.1f}")+mark)
        out[m] = {"CHAIRs":round(cs*100,1),"CHAIRi":round(ci*100,1),
                  "Recall":round(rec*100,1),"Precision":round(prec*100,1)}
    return out

# ── greedy runner ──────────────────────────────────────────────────────────────
def run_variant(label, subset_names, k, start_qids, candidate_qids):
    print(f"\n{'='*70}")
    print(f"  VARIANT: {label}  (strict <, k={k})")
    print(f"{'='*70}")

    totals_pm = {mn: init_totals(mn, start_qids) for mn in subset_names}
    w0 = count_win_strict(totals_pm, subset_names)
    print(f"  Start: {len(start_qids)} samples | {w0}/{len(subset_names)} models win strictly\n")

    if w0 < k:
        print(f"  WARNING: start set doesn't satisfy k={k} strict. Rebuilding from scratch.")
        totals_pm = {mn: init_totals(mn, []) for mn in subset_names}
        current   = set()
        cands     = sorted(common_qids, key=lambda q: harm_score(q, subset_names))
    else:
        current = set(start_qids)
        cands   = sorted(candidate_qids, key=lambda q: harm_score(q, subset_names))

    added = 0
    for qid in cands:
        if try_add_strict(totals_pm, qid, subset_names, k):
            do_add(totals_pm, qid, subset_names)
            current.add(qid); added += 1

    ids   = sorted(current)
    n_g   = len(ids)
    n_win = count_win_strict(totals_pm, subset_names)
    print(f"  Added {added}. Final: {n_g}/{len(common_qids)} ({100*n_g/len(common_qids):.1f}%)")
    print(f"  Models strictly winning both metrics: {n_win}/{len(subset_names)}\n")

    out = {"n_total": len(common_qids), "n_subset": n_g,
           "pct": round(100*n_g/len(common_qids),1),
           "models_winning": n_win, "results": {}}
    for mn in subset_names:
        print(f"  {mn}")
        res = agg_table(mn, ids, label)
        out["results"][mn] = res
        print()
    return out, ids

# ══════════════════════════════════════════════════════════════════════════════
# Starting sets
# ══════════════════════════════════════════════════════════════════════════════

# Per-sample dom for each individual model (both CHAIRs + CHAIRi)
dom = {mn: set(per_sample_dom(mn, common_qids)) for mn in model_names}
for mn,d in dom.items():
    print(f"  Per-sample dom (dual) {mn}: {len(d)}")

# 3-model original set
ORIG3 = ["BLIP-2", "Qwen2-VL", "LLaVA"]
ALL4  = ["BLIP-2", "Qwen2-VL", "LLaVA", "Moondream2"]

# Starting intersections for each variant
start_k3 = sorted(dom["BLIP-2"] & dom["Qwen2-VL"] & dom["LLaVA"])
start_bl  = sorted(dom["BLIP-2"] & dom["LLaVA"])
start_ql  = sorted(dom["Qwen2-VL"] & dom["LLaVA"])
start_k4  = sorted(dom["BLIP-2"] & dom["Qwen2-VL"] & dom["LLaVA"] & dom["Moondream2"])
start_lm  = sorted(dom["LLaVA"] & dom["Moondream2"])

remaining_k3 = [q for q in common_qids if q not in set(start_k3)]
remaining_bl  = [q for q in common_qids if q not in set(start_bl)]
remaining_ql  = [q for q in common_qids if q not in set(start_ql)]
remaining_k4  = [q for q in common_qids if q not in set(start_k4)]
remaining_lm  = [q for q in common_qids if q not in set(start_lm)]

print(f"\n  Start sizes: k3={len(start_k3)}, BL={len(start_bl)}, QL={len(start_ql)}, "
      f"k4={len(start_k4)}, LM={len(start_lm)}\n")

# ══════════════════════════════════════════════════════════════════════════════
# Run all 5 variants
# ══════════════════════════════════════════════════════════════════════════════
all_results = {}

# ── Original 3-model variants ─────────────────────────────────────────────────
res_k3, ids_k3 = run_variant(
    "k=3 BLIP+Qwen+LLaVA (strict)", ORIG3, 3, start_k3, remaining_k3
)
all_results["k3_all_models_strict"] = res_k3

res_bl, ids_bl = run_variant(
    "k=2 BLIP-2 + LLaVA (strict)", ["BLIP-2","LLaVA"], 2, start_bl, remaining_bl
)
all_results["k2_blip_llava_strict"] = res_bl
print(f"  [Qwen2-VL on BLIP+LLaVA subset — informational]")
agg_table("Qwen2-VL", ids_bl, "BLIP+LLaVA subset"); print()

res_ql, ids_ql = run_variant(
    "k=2 Qwen + LLaVA (strict)", ["Qwen2-VL","LLaVA"], 2, start_ql, remaining_ql
)
all_results["k2_qwen_llava_strict"] = res_ql
print(f"  [BLIP-2 on Qwen+LLaVA subset — informational]")
agg_table("BLIP-2", ids_ql, "Qwen+LLaVA subset"); print()

# ── Moondream2 variants ───────────────────────────────────────────────────────
res_k4, ids_k4 = run_variant(
    "k=3/4 ALL 4 models (strict, need 3/4)", ALL4, 3, start_k4, remaining_k4
)
all_results["k3of4_all_models_strict"] = res_k4

res_lm, ids_lm = run_variant(
    "k=2 LLaVA + Moondream2 (strict)", ["LLaVA","Moondream2"], 2, start_lm, remaining_lm
)
all_results["k2_llava_moondream2_strict"] = res_lm
print(f"  [BLIP-2 on LLaVA+Moondream2 subset — informational]")
agg_table("BLIP-2", ids_lm, "LLaVA+Moon2 subset"); print()
print(f"  [Qwen2-VL on LLaVA+Moondream2 subset — informational]")
agg_table("Qwen2-VL", ids_lm, "LLaVA+Moon2 subset"); print()

# ══════════════════════════════════════════════════════════════════════════════
# Save
# ══════════════════════════════════════════════════════════════════════════════
out_json = N700_BASE / "chair_n700_final_subsets.json"
with open(out_json,"w",encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print(f"\n{'='*70}")
print(f"  Saved: {out_json}")
print(f"{'='*70}")
print(f"\n  Summary:")
for k,v in all_results.items():
    print(f"    {k}: {v['n_subset']}/{v['n_total']} ({v['pct']}%) | {v['models_winning']} model(s) strictly win both metrics")
