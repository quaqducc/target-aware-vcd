#!/usr/bin/env python3
"""
Build Pascal VOC annotation cache for CHAIR evaluation.

Chiến lược:
  - Load CHAIRStrict pkl hiện có (giữ synonym dict + caption_to_words)
  - Thay imid_to_objects bằng VOC XML annotations
  - Map 20 VOC categories → COCO canonical names (VOC ⊂ COCO)
  - Bỏ qua objects đánh dấu difficult=1

Output:
  chair_voc_<prefix>.pkl        — evaluator đã patch
  eval_sets/voc/<prefix>/
      questions.jsonl           — question file cho inference
      imid_map.json             — int_id → "2007_000032"

Usage:
  python scripts/build_voc_chair.py \\
      --voc-root /data/VOCdevkit/VOC2007 \\
      --split test \\
      --prefix voc2007_test

  python scripts/build_voc_chair.py \\
      --voc-root /data/VOCdevkit/VOC2012 \\
      --split val \\
      --prefix voc2012_val
"""
import argparse, json, pickle, sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_chair import CHAIRStrict  # noqa: F401 — pickle needs CHAIRStrict in __main__

# ── VOC category → COCO canonical node word ────────────────────────────────
# Tất cả 20 VOC category đều có trong COCO synonym list.
# canonical = phần tử đầu tiên của mỗi dòng trong synonyms_txt.
VOC_TO_COCO: dict[str, str] = {
    "aeroplane":   "airplane",       # "airplane, jetliner, plane..."
    "bicycle":     "bicycle",
    "bird":        "bird",
    "boat":        "boat",
    "bottle":      "bottle",
    "bus":         "bus",
    "car":         "car",
    "cat":         "cat",
    "chair":       "chair",
    "cow":         "cow",
    "diningtable": "dining table",   # "dining table, table, desk"
    "dog":         "dog",
    "horse":       "horse",
    "motorbike":   "motorcycle",     # "motorcycle, scooter, motor bike..."
    "person":      "person",
    "pottedplant": "potted plant",   # "potted plant, houseplant"
    "sheep":       "sheep",
    "sofa":        "couch",          # "couch, sofa, recliner..."
    "train":       "train",
    "tvmonitor":   "tv",             # "tv, monitor, televison, television"
}


def parse_voc_xml(ann_path: Path, skip_difficult: bool = True) -> set[str]:
    """Parse một VOC XML file, trả về set COCO canonical objects trong ảnh."""
    tree = ET.parse(ann_path)
    root = tree.getroot()
    objects: set[str] = set()
    for obj in root.findall("object"):
        difficult = obj.findtext("difficult", default="0")
        if skip_difficult and difficult.strip() == "1":
            continue
        name = obj.findtext("name", default="").strip().lower()
        canonical = VOC_TO_COCO.get(name)
        if canonical:
            objects.add(canonical)
    return objects


def build(voc_root: Path, split: str, prefix: str,
          skip_difficult: bool, question_text: str):

    # ── 1. đọc split file ──────────────────────────────────────────────────
    split_file = voc_root / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    image_names = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
    print(f"Split '{split}': {len(image_names)} images")

    ann_dir = voc_root / "Annotations"
    img_dir = voc_root / "JPEGImages"

    # ── 2. parse XML → imid_to_objects ────────────────────────────────────
    imid_to_objects: dict[int, set[str]] = {}
    imid_map: dict[int, str] = {}          # int_id → "2007_000032"
    missing_ann = 0

    for idx, name in enumerate(image_names):
        ann_path = ann_dir / f"{name}.xml"
        if not ann_path.exists():
            missing_ann += 1
            continue
        objects = parse_voc_xml(ann_path, skip_difficult=skip_difficult)
        imid_to_objects[idx] = objects
        imid_map[idx] = name

    print(f"Parsed annotations: {len(imid_to_objects)}/{len(image_names)} "
          f"({missing_ann} missing XML)")

    # category coverage stats
    cat_counts: dict[str, int] = {}
    for objs in imid_to_objects.values():
        for o in objs:
            cat_counts[o] = cat_counts.get(o, 0) + 1
    print("Category counts (COCO canonical):")
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:<18} {cnt}")

    # ── 3. patch CHAIRStrict pkl ───────────────────────────────────────────
    pkl_src = ROOT / "chair_strict.pkl"
    if not pkl_src.exists():
        raise FileNotFoundError(
            f"chair_strict.pkl not found at {pkl_src}. "
            "Run eval_chair.py --build-cache-only first."
        )
    with open(pkl_src, "rb") as f:
        chair = pickle.load(f)

    # Verify canonical names are in the synonym dict
    bad = [c for c in VOC_TO_COCO.values() if c not in chair.inverse_synonym_dict]
    if bad:
        raise ValueError(f"Canonical names not in synonym dict: {bad}")

    chair.imid_to_objects = imid_to_objects
    chair.voc_root  = str(voc_root)
    chair.voc_split = split

    pkl_dst = ROOT / f"chair_voc_{prefix}.pkl"
    with open(pkl_dst, "wb") as f:
        pickle.dump(chair, f)
    print(f"\nSaved evaluator: {pkl_dst}")

    # ── 4. generate question file ──────────────────────────────────────────
    out_dir = ROOT / "eval_sets" / "voc" / prefix
    out_dir.mkdir(parents=True, exist_ok=True)

    q_path = out_dir / "questions.jsonl"
    with open(q_path, "w", encoding="utf-8") as f:
        for idx, name in imid_map.items():
            img_file = f"{name}.jpg"
            # Check image exists (warn only — don't abort)
            if not (img_dir / img_file).exists():
                img_file = f"{name}.JPEG"  # fallback
            record = {
                "question_id": idx,
                "image":       img_file,
                "text":        question_text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Question file: {q_path}  ({len(imid_map)} samples)")

    map_path = out_dir / "imid_map.json"
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in imid_map.items()}, f, indent=2)
    print(f"ID map:        {map_path}")

    print(f"\nDone. To run inference, point --image-dir to {img_dir}")
    print(f"      and --question-file to {q_path}")
    print(f"      and use --chair-cache {pkl_dst.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc-root", required=True,
                    help="Path to VOCdevkit/VOC<year>/ (contains Annotations/, JPEGImages/, ImageSets/)")
    ap.add_argument("--split", default="test",
                    help="Split name, e.g. 'test' (VOC2007) or 'val' (VOC2012)")
    ap.add_argument("--prefix", default=None,
                    help="Output prefix, default: <year>_<split> derived from --voc-root")
    ap.add_argument("--keep-difficult", action="store_true",
                    help="Include objects marked difficult=1 in GT (default: skip)")
    ap.add_argument("--question",
                    default="Please describe this image in detail.",
                    help="Question text for each sample")
    args = ap.parse_args()

    voc_root = Path(args.voc_root).resolve()
    if not voc_root.exists():
        raise FileNotFoundError(f"VOC root not found: {voc_root}")

    prefix = args.prefix or f"{voc_root.name}_{args.split}"  # e.g. "VOC2007_test"

    build(
        voc_root       = voc_root,
        split          = args.split,
        prefix         = prefix,
        skip_difficult = not args.keep_difficult,
        question_text  = args.question,
    )


if __name__ == "__main__":
    main()
