#!/usr/bin/env python3
"""
Thu thập fail cases của LGVCD trên n700:
  Fail = mẫu mà lgvcd_CHAIRi > min(other_methods_CHAIRi)
         tức lgvcd KHÔNG là phương pháp tốt nhất (CHAIRi thấp nhất) trên mẫu đó.

Output: outputs/fail_analysis/<model>/
  lgvcd_fails.jsonl  — mỗi dòng 1 mẫu thất bại
  summary.json       — thống kê tổng hợp
"""
import sys, json, pickle
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
N700_BASE = ROOT / "results_n700_server"
OUT_BASE  = ROOT / "outputs" / "fail_analysis"
sys.path.insert(0, str(ROOT / "scripts"))

MODELS = {
    "blip2_opt":   N700_BASE / "blip2_opt_n700"  / "jsonl",
    "qwen2vl2b":   N700_BASE / "qwen2vl2b_n700"  / "jsonl",
    "llava":       N700_BASE / "n700",
    "moondream2":  N700_BASE / "moondream2_n700",
}
METHODS_ALL = ["regular", "vcd", "lgvcd", "icd", "sid"]

from eval_chair import CHAIRStrict  # noqa
with open(ROOT / "chair_strict.pkl", "rb") as f:
    chair = pickle.load(f)

def eval_one(imid: int, text: str) -> dict:
    words, node_words, _, _ = chair.caption_to_words(text)
    gt = chair.imid_to_objects.get(imid, set())
    hall = sum(1 for _, nw in zip(words, node_words) if nw not in gt)
    hall_words = [nw for _, nw in zip(words, node_words) if nw not in gt]
    rec  = {nw for _, nw in zip(words, node_words) if nw in gt}
    return {
        "CHAIRs": int(hall > 0),
        "CHAIRi": hall / len(words) if words else 0.0,
        "n_hall": hall,
        "n_gen":  len(words),
        "hall_words": hall_words,
        "rec_words":  sorted(rec),
        "gt_objects": sorted(gt),
    }

for model_slug, results_dir in MODELS.items():
    print(f"\n{'='*60}")
    print(f"  {model_slug}  [{results_dir}]")
    print(f"{'='*60}")

    texts: dict[str, dict[int, str]] = {}
    for m in METHODS_ALL:
        p = results_dir / f"{m}.jsonl"
        if not p.is_file():
            continue
        d = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                d[int(r["question_id"])] = r["text"]
        texts[m] = d

    if "lgvcd" not in texts:
        print("  lgvcd.jsonl missing — skip")
        continue

    avail    = [m for m in METHODS_ALL if m in texts]
    all_qids = sorted(set.intersection(*[set(d.keys()) for d in texts.values()]))
    print(f"  Methods: {avail} | Samples: {len(all_qids)}")

    # Per-sample eval
    per_sample: dict[int, dict] = {}
    for qid in all_qids:
        per_sample[qid] = {m: eval_one(qid, texts[m][qid]) for m in avail}

    # Fail: lgvcd CHAIRi STRICTLY WORSE than at least one other method
    # (ties at 0 không tính là fail — cả hai đều tốt như nhau)
    EPS = 1e-9
    fails = []
    for qid in all_qids:
        ps = per_sample[qid]
        lgvcd_ci = ps["lgvcd"]["CHAIRi"]
        others_ci = {m: ps[m]["CHAIRi"] for m in avail if m != "lgvcd"}
        # strictly better: m_ci < lgvcd_ci (lgvcd worse)
        beaten_by = [m for m, ci in others_ci.items() if ci < lgvcd_ci - EPS]
        if not beaten_by:
            continue  # lgvcd best or tied — not a fail case

        record = {
            "question_id": qid,
            "lgvcd_CHAIRi": round(lgvcd_ci * 100, 2),
            "lgvcd_CHAIRs": ps["lgvcd"]["CHAIRs"],
            "lgvcd_n_hall": ps["lgvcd"]["n_hall"],
            "lgvcd_n_gen":  ps["lgvcd"]["n_gen"],
            "lgvcd_hall_words": ps["lgvcd"]["hall_words"],
            "lgvcd_text": texts["lgvcd"][qid],
            "methods": {},
            "beaten_by": beaten_by,
        }
        for m in avail:
            if m == "lgvcd":
                continue
            record["methods"][m] = {
                "CHAIRi":     round(ps[m]["CHAIRi"] * 100, 2),
                "CHAIRs":     ps[m]["CHAIRs"],
                "n_hall":     ps[m]["n_hall"],
                "hall_words": ps[m]["hall_words"],
                "text":       texts[m][qid],
            }
        fails.append(record)

    n_fail = len(fails)
    n_total = len(all_qids)
    pct = 100 * n_fail / n_total if n_total else 0
    print(f"  Fail cases: {n_fail}/{n_total} ({pct:.1f}%)")

    # Sort by severity: how much worse lgvcd is vs best other method
    fails.sort(key=lambda r: r["lgvcd_CHAIRi"] - min(
        r["methods"][m]["CHAIRi"] for m in r["methods"]
    ), reverse=True)

    # Breakdown: which methods most often beat lgvcd
    beaten_counts = {m: 0 for m in avail if m != "lgvcd"}
    for r in fails:
        for m in r["beaten_by"]:
            beaten_counts[m] += 1
    print(f"  Beaten-by counts: {beaten_counts}")

    # Save
    out_dir = OUT_BASE / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    out_jsonl = out_dir / "lgvcd_fails.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in fails:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Saved: {out_jsonl}")

    summary = {
        "model": model_slug,
        "n_total": n_total,
        "n_fail": n_fail,
        "pct_fail": round(pct, 1),
        "methods_available": avail,
        "beaten_by_counts": beaten_counts,
        "top10_worst": [
            {"question_id": r["question_id"],
             "lgvcd_CHAIRi": r["lgvcd_CHAIRi"],
             "best_other": min(r["methods"][m]["CHAIRi"] for m in r["methods"]),
             "beaten_by": r["beaten_by"]}
            for r in fails[:10]
        ],
    }
    out_sum = out_dir / "summary.json"
    with open(out_sum, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {out_sum}")

print(f"\n{'='*60}")
print(f"  Done. Output: {OUT_BASE}")
print(f"{'='*60}")
