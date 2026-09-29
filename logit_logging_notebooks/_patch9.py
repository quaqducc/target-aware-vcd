"""
Patch 9:
  A. Question generation: support jeffaudi numeric filenames (000000000001.jpg)
     in addition to COCO standard (COCO_val2014_*.jpg)
  B. Model load: add fp16=True to prevent auto-bf16 conversion on P100 (sm_60)
"""
import json, sys

NB = "log_logits_qwen_vl_chat.ipynb"
with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

# ── Patch A: Question generation cell ────────────────────────────────────────
OLD_QGEN = (
    "if not os.path.exists(QUESTIONS_FILE):\n"
    "    img_dir    = Path(IMAGE_DIR)\n"
    "    candidates = sorted(\n"
    "        p.name for p in img_dir.glob(\"COCO_val2014_*.jpg\")\n"
    "        if int(p.stem.split(\"_\")[-1]) not in _EVAL_IDS\n"
    "    )\n"
    "    random.seed(SEED_QUESTIONS)\n"
    "    selected = sorted(random.sample(candidates, min(N_TOTAL, len(candidates))))\n"
    "    with open(QUESTIONS_FILE, \"w\", encoding=\"utf-8\") as f:\n"
    "        for name in selected:\n"
    "            qid = int(name.split(\"_\")[-1].split(\".\")[0])\n"
    "            f.write(json.dumps({\"question_id\": qid, \"image\": name, \"text\": PROMPT}) + \"\\n\")\n"
    "    print(f\"Generated {len(selected)} questions \\u2192 {QUESTIONS_FILE}\")\n"
    "else:\n"
    "    print(f\"Using existing {QUESTIONS_FILE}\")"
)
NEW_QGEN = (
    "if not os.path.exists(QUESTIONS_FILE):\n"
    "    img_dir = Path(IMAGE_DIR)\n"
    "    # Support both COCO standard (COCO_val2014_*.jpg) and jeffaudi/YOLOv3 numeric (000000000001.jpg)\n"
    "    coco_files = list(img_dir.glob(\"COCO_val2014_*.jpg\"))\n"
    "    if coco_files:\n"
    "        candidates = sorted(\n"
    "            p.name for p in coco_files\n"
    "            if int(p.stem.split(\"_\")[-1]) not in _EVAL_IDS\n"
    "        )\n"
    "        def _get_qid(name: str) -> int:\n"
    "            return int(name.split(\"_\")[-1].split(\".\")[0])\n"
    "    else:\n"
    "        # jeffaudi/YOLOv3: filenames like 000000000001.jpg\n"
    "        all_jpgs = list(img_dir.glob(\"*.jpg\"))\n"
    "        print(f\"[debug] IMAGE_DIR has {len(all_jpgs)} *.jpg files (numeric naming)\")\n"
    "        candidates = sorted(\n"
    "            p.name for p in all_jpgs\n"
    "            if p.stem.isdigit() and int(p.stem) not in _EVAL_IDS\n"
    "        )\n"
    "        def _get_qid(name: str) -> int:\n"
    "            return int(name.split(\".\")[0])\n"
    "    random.seed(SEED_QUESTIONS)\n"
    "    selected = sorted(random.sample(candidates, min(N_TOTAL, len(candidates))))\n"
    "    with open(QUESTIONS_FILE, \"w\", encoding=\"utf-8\") as f:\n"
    "        for name in selected:\n"
    "            qid = _get_qid(name)\n"
    "            f.write(json.dumps({\"question_id\": qid, \"image\": name, \"text\": PROMPT}) + \"\\n\")\n"
    "    print(f\"Generated {len(selected)} questions \\u2192 {QUESTIONS_FILE}\")\n"
    "else:\n"
    "    print(f\"Using existing {QUESTIONS_FILE}\")"
)

qgen_cell = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "QUESTIONS_FILE" in src and "PROMPT" in src and "_EVAL_IDS" in src and "COCO_val2014" in src:
        qgen_cell = (i, cell)
        break

if qgen_cell is None:
    sys.exit("ERROR: question generation cell not found")

i_q, cell_q = qgen_cell
src_q = "".join(cell_q["source"])

if "_get_qid" in src_q:
    print("Patch A: numeric naming support already present, skip")
elif OLD_QGEN in src_q:
    src_q = src_q.replace(OLD_QGEN, NEW_QGEN)
    nb["cells"][i_q]["source"] = [src_q]
    print("Patch A: question generation patched for jeffaudi numeric filenames OK")
else:
    # Try flexible substring match
    old_glob = '        p.name for p in img_dir.glob("COCO_val2014_*.jpg")\n'
    if old_glob in src_q:
        # Replace the whole if block using a simpler approach
        idx = src_q.find("if not os.path.exists(QUESTIONS_FILE):")
        idx_else = src_q.find("else:\n    print(f\"Using existing {QUESTIONS_FILE}\")", idx)
        if idx >= 0 and idx_else >= 0:
            end_idx = idx_else + len("else:\n    print(f\"Using existing {QUESTIONS_FILE}\")")
            src_q = src_q[:idx] + NEW_QGEN + src_q[end_idx:]
            nb["cells"][i_q]["source"] = [src_q]
            print("Patch A: question generation patched (flexible match) OK")
        else:
            sys.exit(f"ERROR: cannot locate block boundaries in question cell")
    else:
        print(f"WARNING: OLD_QGEN not found. Cell source (first 300):\n{src_q[:300]}")
        sys.exit("ERROR: Patch A failed")

# ── Patch B: Model load cell — add fp16=True ─────────────────────────────────
OLD_FP16 = (
    "model = AutoModelForCausalLM.from_pretrained(\n"
    "    MODEL_PATH,\n"
    "    device_map=\"auto\",\n"
    "    torch_dtype=torch.float16,\n"
    "    trust_remote_code=True,\n"
    ").eval()"
)
NEW_FP16 = (
    "model = AutoModelForCausalLM.from_pretrained(\n"
    "    MODEL_PATH,\n"
    "    device_map=\"auto\",\n"
    "    torch_dtype=torch.float16,\n"
    "    fp16=True,   # prevent auto-bf16 (bf16 needs sm_80+; P100 is sm_60)\n"
    "    trust_remote_code=True,\n"
    ").eval()"
)

load_cell = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "AutoModelForCausalLM.from_pretrained" in src and "device_map" in src:
        load_cell = (i, cell)
        break

if load_cell is None:
    sys.exit("ERROR: model load cell not found")

i_l, cell_l = load_cell
src_l = "".join(cell_l["source"])

if "fp16=True" in src_l:
    print("Patch B: fp16=True already present, skip")
elif OLD_FP16 in src_l:
    src_l = src_l.replace(OLD_FP16, NEW_FP16)
    nb["cells"][i_l]["source"] = [src_l]
    print("Patch B: fp16=True added to from_pretrained OK")
else:
    print(f"WARNING: OLD_FP16 not found (may be whitespace variant).\nCell (first 400):\n{src_l[:400]}")
    # Try without trailing .eval()
    alt_old = (
        "    device_map=\"auto\",\n"
        "    torch_dtype=torch.float16,\n"
        "    trust_remote_code=True,\n"
        ")"
    )
    alt_new = (
        "    device_map=\"auto\",\n"
        "    torch_dtype=torch.float16,\n"
        "    fp16=True,   # prevent auto-bf16 (bf16 needs sm_80+; P100 is sm_60)\n"
        "    trust_remote_code=True,\n"
        ")"
    )
    if alt_old in src_l:
        src_l = src_l.replace(alt_old, alt_new)
        nb["cells"][i_l]["source"] = [src_l]
        print("Patch B: fp16=True added (alt match) OK")
    else:
        print("WARNING: Patch B skipped — cannot find from_pretrained kwargs")

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"\nSaved: {NB}")
