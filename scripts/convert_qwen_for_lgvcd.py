#!/usr/bin/env python3
"""Convert qwen.zip (Qwen-VL-Chat format) sang format chuẩn cho LGVCD pipeline.

Differences cần xử lý:
  1. Header: {"question_id": N} → thêm "sample_start": True
  2. neg_topk: sorted theo neg's own logits → align vào pos_topk positions
  3. Extract captions từ chosen_token_str (không cần chạy model lại)

Output:
  data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl  ← format chuẩn
  data/qwen2vl2b/answers.jsonl                     ← {question_id, text}
"""
from __future__ import annotations
import argparse, json, zipfile
from pathlib import Path
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]


def _align_neg_to_pos(pos_topk: dict, neg_topk: dict) -> dict:
    """Return neg_topk với token_ids = pos_topk.token_ids (aligned),
    logits = neg logits tại cùng positions (fallback = min neg logit nếu không có)."""
    neg_lookup = {tid: logit
                  for tid, logit in zip(neg_topk["token_ids"], neg_topk["logits"])}
    min_neg = min(neg_topk["logits"]) if neg_topk["logits"] else -1e9
    aligned_logits = [neg_lookup.get(pid, min_neg) for pid in pos_topk["token_ids"]]
    return {
        "token_ids": list(pos_topk["token_ids"]),
        "logits":    aligned_logits,
    }


def convert(
    zip_path: Path,
    out_logits: Path,
    out_answers: Path,
    max_samples: int = 8000,
) -> None:
    out_logits.parent.mkdir(parents=True, exist_ok=True)

    # Resume: collect done question_ids
    done_ids: set[int] = set()
    if out_logits.is_file():
        with open(out_logits, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line) if line.strip() else {}
                if obj.get("sample_start"):
                    done_ids.add(int(obj["question_id"]))
    print(f"Resume: {len(done_ids)} samples already converted.")

    n_samples = 0
    with zipfile.ZipFile(zip_path) as z:
        fname = next(n for n in z.namelist() if n.endswith(".jsonl"))
        with (z.open(fname) as fh,
              open(out_logits, "a", encoding="utf-8") as flog,
              open(out_answers, "a", encoding="utf-8") as fans):

            current_qid: int | None = None
            current_steps: list[dict] = []

            def _flush():
                nonlocal n_samples
                if current_qid is None or current_qid in done_ids:
                    return
                # Write header
                flog.write(json.dumps({"sample_start": True,
                                       "question_id": current_qid},
                                      ensure_ascii=False) + "\n")
                # Write steps (normalized)
                for step in current_steps:
                    pos_topk = step["pos_topk"]
                    neg_topk_aligned = _align_neg_to_pos(pos_topk, step["neg_topk"])
                    rec = {
                        "step":              step["step"],
                        "chosen_token_id":   step["chosen_token_id"],
                        "chosen_token_str":  step.get("chosen_token_str", ""),
                        "pos_topk": {
                            "token_ids": pos_topk["token_ids"],
                            "logits":    pos_topk["logits"],
                        },
                        "neg_topk": neg_topk_aligned,
                    }
                    flog.write(json.dumps(rec, ensure_ascii=False) + "\n")
                flog.flush()

                # Write answer (caption)
                caption = "".join(s.get("chosen_token_str", "") for s in current_steps)
                fans.write(json.dumps({"question_id": current_qid, "text": caption.strip()},
                                      ensure_ascii=False) + "\n")
                fans.flush()
                n_samples += 1

            pbar = tqdm(desc="convert", unit="samples", total=max_samples, ncols=90)
            for raw in fh:
                obj = json.loads(raw.decode("utf-8"))
                if "step" not in obj:
                    # Header line (skip malformed records without question_id)
                    if "question_id" not in obj:
                        continue
                    _flush()
                    n_samples_done = n_samples + len(done_ids)
                    if n_samples_done >= max_samples:
                        break
                    current_qid = int(obj["question_id"])
                    current_steps = []
                    if current_qid not in done_ids:
                        pbar.update(1)
                else:
                    current_steps.append(obj)
            else:
                _flush()  # last sample
            pbar.close()

    total = n_samples + len(done_ids)
    print(f"\nDone. {total} samples converted.")
    print(f"  Logits → {out_logits}")
    print(f"  Answers → {out_answers}")


def main():
    p = argparse.ArgumentParser(description="Convert qwen.zip to LGVCD-compatible format")
    p.add_argument("--zip", type=Path,
                   default=_ROOT / "Logit Logs Ver 2" / "qwen.zip")
    p.add_argument("--out-logits", type=Path,
                   default=_ROOT / "data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl")
    p.add_argument("--out-answers", type=Path,
                   default=_ROOT / "data/qwen2vl2b/answers.jsonl")
    p.add_argument("--max-samples", type=int, default=8000)
    args = p.parse_args()

    # Note: qwen.zip path uses backslash on Windows
    zip_path = Path(str(args.zip))
    if not zip_path.is_file():
        zip_path = _ROOT.parent / "Logit Logs Ver 2" / "qwen.zip"

    print(f"Source zip : {zip_path} ({zip_path.stat().st_size/1e9:.1f} GB)")
    print(f"Max samples: {args.max_samples}")
    convert(zip_path, args.out_logits, args.out_answers, args.max_samples)


if __name__ == "__main__":
    main()
