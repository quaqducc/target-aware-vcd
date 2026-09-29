#!/usr/bin/env python3
"""
LGVCD Fail-Case Analysis — full pipeline.

Xác định, phân loại và tổng hợp fail cases của LGVCD trên COCO + VOC,
5 model, so sánh với tất cả 4 phương pháp còn lại.

Định nghĩa fail (per sample, per model):
  LGVCD CHAIRi > min(CHAIRi của regular/vcd/icd/sid)

Output:
  results/fail_analysis/
    raw/  <ds>_<model>.jsonl      — per-sample record (win + fail)
    summary.json                  — aggregate stats: fail rates, beater dist,
                                    severity, object category, cross-model,
                                    cross-dataset
    top_fails.json                — top N most severe fail samples với captions
"""

import sys, json, pickle, io
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_chair import CHAIRStrict  # noqa: F401

# ── config ────────────────────────────────────────────────────────────────────
METHODS  = ["regular", "vcd", "lgvcd", "icd", "sid"]
MODELS   = ["blip2_opt", "moondream2", "qwen2vl2b", "llava", "qwen_chat"]
OTHERS   = [m for m in METHODS if m != "lgvcd"]

DATASETS = {
    "coco": {
        "base":    ROOT / "results" / "coco",
        "pkl":     ROOT / "chair_strict.pkl",
        "img_dir": ROOT / "eval_sets" / "images" / "val2014",
        "img_fmt": lambda qid: f"COCO_val2014_{int(qid):012d}.jpg",
    },
    "voc": {
        "base":    ROOT / "results" / "voc",
        "pkl":     ROOT / "chair_voc_voc2007_test.pkl",
        "img_dir": None,
        "img_fmt": None,
    },
}

SEVERITY_BINS = [
    ("mild",     0.00, 0.05),
    ("moderate", 0.05, 0.15),
    ("severe",   0.15, float("inf")),
]

OUT = ROOT / "results" / "fail_analysis"
OUT_RAW = OUT / "raw"
OUT_RAW.mkdir(parents=True, exist_ok=True)

TOP_N_FAILS = 30   # per (dataset, model) — most severe

# ── helpers ───────────────────────────────────────────────────────────────────
def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def load_jsonl(path):
    data = {}
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                data[int(r["question_id"])] = r["text"]
    return data

def eval_one(chair, imid, text):
    words, node_words, _, _ = chair.caption_to_words(text)
    gt = chair.imid_to_objects.get(imid, set())
    hall = sum(1 for nw in node_words if nw not in gt)
    recall_set = {nw for nw in node_words if nw in gt}
    n_gen = len(words)
    ci = hall / n_gen if n_gen > 0 else 0.0
    return {
        "CHAIRs":   int(hall > 0),
        "CHAIRi":   ci,
        "n_hall":   hall,
        "n_gen":    n_gen,
        "n_gt":     len(gt),
        "n_recall": len(recall_set),
        "gt_objects": sorted(gt),
    }

def severity_label(margin):
    for label, lo, hi in SEVERITY_BINS:
        if lo <= margin < hi:
            return label
    return "severe"

def img_path(ds_cfg, qid):
    if ds_cfg["img_dir"] is None or ds_cfg["img_fmt"] is None:
        return None
    p = ds_cfg["img_dir"] / ds_cfg["img_fmt"](qid)
    return str(p) if p.exists() else None


# ══════════════════════════════════════════════════════════════════════════════
# PASS 1 — per-sample evaluation for every (dataset, model)
# ══════════════════════════════════════════════════════════════════════════════

# Cache pkls (loaded once per dataset)
chairs_cache = {}

# all_records[ds][model] = list of per-sample dicts (all samples)
all_records = defaultdict(dict)

for ds_name, ds_cfg in DATASETS.items():
    print(f"\n{'='*68}")
    print(f"  DATASET: {ds_name.upper()}")
    print(f"{'='*68}")

    chair = load_pkl(ds_cfg["pkl"])
    chairs_cache[ds_name] = chair

    for model in MODELS:
        results_dir = ds_cfg["base"] / model
        texts = {}
        for method in METHODS:
            p = results_dir / f"{method}.jsonl"
            if p.is_file():
                texts[method] = load_jsonl(p)
        if "lgvcd" not in texts:
            print(f"  [{model}] lgvcd.jsonl missing — skip")
            continue

        avail   = [m for m in METHODS if m in texts]
        others  = [m for m in OTHERS  if m in texts]
        all_qids = sorted(set.intersection(*[set(d.keys()) for d in texts.values()]))

        print(f"  {model:<14}  n={len(all_qids)}  methods={avail}")

        records = []
        for qid in all_qids:
            metrics = {m: eval_one(chair, qid, texts[m][qid]) for m in avail}
            lgvcd_ci = metrics["lgvcd"]["CHAIRi"]
            lgvcd_cs = metrics["lgvcd"]["CHAIRs"]
            best_other_ci  = min(metrics[m]["CHAIRi"] for m in others)
            margin         = lgvcd_ci - best_other_ci          # >0 = fail
            beaters        = [m for m in others if metrics[m]["CHAIRi"] < lgvcd_ci]
            is_fail        = lgvcd_ci > best_other_ci

            # GT objects (use lgvcd's eval, GT is shared)
            gt_objects = metrics["lgvcd"]["gt_objects"]

            rec = {
                "qid":          qid,
                "is_fail":      is_fail,
                "margin":       round(margin, 5),
                "severity":     severity_label(margin) if is_fail else "win",
                "beaters":      beaters,
                "lgvcd_chairi": round(lgvcd_ci, 5),
                "lgvcd_chairs": lgvcd_cs,
                "metrics": {m: {
                    "CHAIRs": metrics[m]["CHAIRs"],
                    "CHAIRi": round(metrics[m]["CHAIRi"], 5),
                    "n_gen":  metrics[m]["n_gen"],
                    "n_gt":   metrics[m]["n_gt"],
                } for m in avail},
                "gt_objects":   gt_objects,
                "n_gt":         metrics["lgvcd"]["n_gt"],
                "img_path":     img_path(ds_cfg, qid),
                "captions":     {m: texts[m][qid] for m in avail},
            }
            records.append(rec)

        all_records[ds_name][model] = records

        # Write raw jsonl (without captions to keep size manageable; captions in top_fails)
        out_path = OUT_RAW / f"{ds_name}_{model}.jsonl"
        with io.open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                slim = {k: v for k, v in r.items() if k != "captions"}
                f.write(json.dumps(slim, ensure_ascii=False) + "\n")

        n_fail = sum(1 for r in records if r["is_fail"])
        print(f"           fail={n_fail}/{len(records)} ({100*n_fail/len(records):.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
# PASS 2 — aggregate statistics
# ══════════════════════════════════════════════════════════════════════════════

summary = {}

for ds_name in all_records:
    ds_sum = {}

    # ── per-model stats ────────────────────────────────────────────────────
    all_qids_in_ds = None
    for model, records in all_records[ds_name].items():
        n      = len(records)
        fails  = [r for r in records if r["is_fail"]]
        n_fail = len(fails)

        # severity distribution
        sev = Counter(r["severity"] for r in fails)

        # beater distribution (flat — each beater counted once per sample it appears)
        beater_cnt = Counter()
        for r in fails:
            for b in r["beaters"]:
                beater_cnt[b] += 1

        # exclusive beater (only one method beats LGVCD)
        excl_beater = Counter()
        for r in fails:
            if len(r["beaters"]) == 1:
                excl_beater[r["beaters"][0]] += 1

        # object category analysis — which GT objects appear most in fail samples
        obj_in_fail = Counter()
        obj_in_all  = Counter()
        for r in records:
            for obj in r["gt_objects"]:
                obj_in_all[obj] += 1
                if r["is_fail"]:
                    obj_in_fail[obj] += 1
        # fail rate per object category
        obj_fail_rate = {}
        for obj, cnt_all in obj_in_all.items():
            cnt_fail = obj_in_fail.get(obj, 0)
            obj_fail_rate[obj] = {
                "fail": cnt_fail, "total": cnt_all,
                "rate": round(cnt_fail / cnt_all, 3),
            }
        # sort by fail rate (min 5 appearances to be meaningful)
        obj_fail_rate_sorted = sorted(
            [(o, v) for o, v in obj_fail_rate.items() if v["total"] >= 5],
            key=lambda x: -x[1]["rate"]
        )

        # margin distribution
        margins = [r["margin"] for r in fails]
        avg_margin = sum(margins) / len(margins) if margins else 0.0
        max_margin = max(margins) if margins else 0.0

        # CHAIRi of regular for fail samples — are we failing on easy images?
        reg_ci_fail = [r["metrics"].get("regular", {}).get("CHAIRi", 0)
                       for r in fails]
        avg_reg_ci_fail = sum(reg_ci_fail) / len(reg_ci_fail) if reg_ci_fail else 0.0

        ds_sum[model] = {
            "n_total":         n,
            "n_fail":          n_fail,
            "fail_rate":       round(n_fail / n, 3),
            "severity":        dict(sev),
            "beater_count":    dict(beater_cnt),
            "exclusive_beater": dict(excl_beater),
            "avg_margin":      round(avg_margin, 4),
            "max_margin":      round(max_margin, 4),
            "avg_reg_chairi_on_fail_samples": round(avg_reg_ci_fail, 4),
            "obj_fail_rate":   dict(obj_fail_rate_sorted[:15]),
        }

        qid_set = {r["qid"] for r in records}
        all_qids_in_ds = qid_set if all_qids_in_ds is None else all_qids_in_ds & qid_set

    # ── cross-model analysis ────────────────────────────────────────────────
    # For each sample in common, how many models fail?
    fail_count_per_qid = Counter()
    for model, records in all_records[ds_name].items():
        for r in records:
            if r["qid"] in all_qids_in_ds and r["is_fail"]:
                fail_count_per_qid[r["qid"]] += 1

    n_models = len(all_records[ds_name])
    cross_model = {
        "n_common_samples": len(all_qids_in_ds),
        "n_models":         n_models,
        "fail_on_n_models": {
            str(k): sum(1 for v in fail_count_per_qid.values() if v == k)
            for k in range(n_models + 1)
        },
        "systematic_fail_qids":  # fail on ALL models
            sorted(q for q, c in fail_count_per_qid.items() if c == n_models),
        "n_no_fail":  # 0 models fail
            len(all_qids_in_ds) - len(fail_count_per_qid),
    }

    # Systematic fail sample details (GT objects + margins)
    sys_fails = []
    for qid in cross_model["systematic_fail_qids"][:50]:  # top 50
        entry = {"qid": qid, "models": {}}
        for model, records in all_records[ds_name].items():
            r = next((x for x in records if x["qid"] == qid), None)
            if r:
                entry["models"][model] = {
                    "margin":   r["margin"],
                    "severity": r["severity"],
                    "beaters":  r["beaters"],
                    "lgvcd_ci": r["lgvcd_chairi"],
                }
        # GT objects from any model record
        for model, records in all_records[ds_name].items():
            r = next((x for x in records if x["qid"] == qid), None)
            if r:
                entry["gt_objects"] = r["gt_objects"]
                break
        sys_fails.append(entry)

    cross_model["systematic_fail_details"] = sys_fails

    summary[ds_name] = {
        "per_model": ds_sum,
        "cross_model": cross_model,
    }

# ── cross-dataset analysis ────────────────────────────────────────────────────
cross_ds = {}
for model in MODELS:
    if model not in all_records.get("coco", {}) or \
       model not in all_records.get("voc", {}):
        continue

    coco_recs = {r["qid"]: r for r in all_records["coco"][model]}
    voc_recs  = {r["qid"]: r for r in all_records["voc"][model]}

    coco_fail_rate = sum(1 for r in coco_recs.values() if r["is_fail"]) / len(coco_recs)
    voc_fail_rate  = sum(1 for r in voc_recs.values()  if r["is_fail"]) / len(voc_recs)

    # Beater pattern comparison
    coco_beater = Counter()
    for r in coco_recs.values():
        if r["is_fail"]:
            for b in r["beaters"]:
                coco_beater[b] += 1

    voc_beater = Counter()
    for r in voc_recs.values():
        if r["is_fail"]:
            for b in r["beaters"]:
                voc_beater[b] += 1

    # Object categories with high fail rate in COCO that also appear in VOC
    coco_obj_fail = {}
    for r in coco_recs.values():
        for obj in r["gt_objects"]:
            if obj not in coco_obj_fail:
                coco_obj_fail[obj] = {"fail": 0, "total": 0}
            coco_obj_fail[obj]["total"] += 1
            if r["is_fail"]:
                coco_obj_fail[obj]["fail"] += 1

    voc_obj_fail = {}
    for r in voc_recs.values():
        for obj in r["gt_objects"]:
            if obj not in voc_obj_fail:
                voc_obj_fail[obj] = {"fail": 0, "total": 0}
            voc_obj_fail[obj]["total"] += 1
            if r["is_fail"]:
                voc_obj_fail[obj]["fail"] += 1

    # Objects appearing in both with fail rate > 0.5 in at least one
    shared_objects = set(coco_obj_fail) & set(voc_obj_fail)
    obj_both = {}
    for obj in shared_objects:
        c = coco_obj_fail[obj]
        v = voc_obj_fail[obj]
        if c["total"] >= 3 and v["total"] >= 3:
            obj_both[obj] = {
                "coco_fail_rate": round(c["fail"] / c["total"], 3),
                "voc_fail_rate":  round(v["fail"] / v["total"], 3),
                "coco_n":         c["total"],
                "voc_n":          v["total"],
            }

    cross_ds[model] = {
        "coco_fail_rate":       round(coco_fail_rate, 3),
        "voc_fail_rate":        round(voc_fail_rate, 3),
        "coco_beater_dist":     dict(coco_beater.most_common()),
        "voc_beater_dist":      dict(voc_beater.most_common()),
        "obj_fail_rate_both_ds": dict(
            sorted(obj_both.items(),
                   key=lambda x: -(x[1]["coco_fail_rate"] + x[1]["voc_fail_rate"]))[:15]
        ),
    }

summary["cross_dataset"] = cross_ds

# ── save summary ──────────────────────────────────────────────────────────────
with io.open(OUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"\nSaved: {OUT / 'summary.json'}")


# ══════════════════════════════════════════════════════════════════════════════
# PASS 3 — top_fails.json: most severe per (dataset, model) WITH captions
# ══════════════════════════════════════════════════════════════════════════════

top_fails = {}
for ds_name, models_recs in all_records.items():
    top_fails[ds_name] = {}
    for model, records in models_recs.items():
        fails = [r for r in records if r["is_fail"]]
        fails_sorted = sorted(fails, key=lambda r: -r["margin"])[:TOP_N_FAILS]
        top_fails[ds_name][model] = [
            {
                "qid":          r["qid"],
                "margin":       r["margin"],
                "severity":     r["severity"],
                "beaters":      r["beaters"],
                "lgvcd_chairi": r["lgvcd_chairi"],
                "lgvcd_chairs": r["lgvcd_chairs"],
                "metrics_summary": {
                    m: {"CHAIRi": v["CHAIRi"], "CHAIRs": v["CHAIRs"]}
                    for m, v in r["metrics"].items()
                },
                "gt_objects":   r["gt_objects"],
                "img_path":     r["img_path"],
                "captions":     r["captions"],
            }
            for r in fails_sorted
        ]

with io.open(OUT / "top_fails.json", "w", encoding="utf-8") as f:
    json.dump(top_fails, f, indent=2, ensure_ascii=False)
print(f"Saved: {OUT / 'top_fails.json'}")
print(f"\n=== DONE  output: {OUT} ===")
