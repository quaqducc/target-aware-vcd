"""
Patch 8:
  1. Config cell: IMAGE_DIR auto-detect path cho jeffaudi/coco-2014-dataset-for-yolov3
  2. Model load cell: _vis_dev/_emb_dev dùng _get_exec_dev (tránh in "meta")
  3. Notebook metadata: cập nhật datasetDataSources
"""
import json, sys

NB = "log_logits_qwen_vl_chat.ipynb"
with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

# ──────────────────────────────────────────────────────────────────────────────
# Patch A: Config cell — IMAGE_DIR auto-detect
# ──────────────────────────────────────────────────────────────────────────────
OLD_IMGDIR = 'IMAGE_DIR     = "/kaggle/input/coco-2014-val/val2014"\n'
NEW_IMGDIR = (
    '_IMAGE_DIR_CANDIDATES = [\n'
    '    "/kaggle/input/coco-2014-dataset-for-yolov3/images/val2014",\n'
    '    "/kaggle/input/coco-2014-dataset-for-yolov3/val2014",\n'
    '    "/kaggle/input/coco-2014-dataset-for-yolov3/coco/images/val2014",\n'
    '    "/kaggle/input/coco-2014-val/val2014",  # fallback\n'
    ']\n'
    'IMAGE_DIR = next((p for p in _IMAGE_DIR_CANDIDATES if os.path.isdir(p)), _IMAGE_DIR_CANDIDATES[0])\n'
    'print(f"IMAGE_DIR = {IMAGE_DIR}")\n'
)

# Find config cell by its content
cfg_cell = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "IMAGE_DIR" in src and "MODEL_PATH" in src and "OUTPUT_JSONL" in src:
        cfg_cell = (i, cell)
        break

if cfg_cell is None:
    sys.exit("ERROR: config cell not found")

i_cfg, cell_cfg = cfg_cell
src_cfg = "".join(cell_cfg["source"])

if "_IMAGE_DIR_CANDIDATES" in src_cfg:
    print("Config cell: IMAGE_DIR auto-detect already present, skip")
elif OLD_IMGDIR not in src_cfg:
    # Try without trailing newline
    old2 = 'IMAGE_DIR     = "/kaggle/input/coco-2014-val/val2014"'
    if old2 in src_cfg:
        src_cfg = src_cfg.replace(old2, NEW_IMGDIR.rstrip("\n"))
        nb["cells"][i_cfg]["source"] = [src_cfg]
        print("Config cell: IMAGE_DIR patched (no trailing newline variant)")
    else:
        sys.exit(f"ERROR: OLD_IMGDIR not found in config cell.\nCell source:\n{src_cfg[:500]}")
else:
    src_cfg = src_cfg.replace(OLD_IMGDIR, NEW_IMGDIR)
    nb["cells"][i_cfg]["source"] = [src_cfg]
    print("Config cell: IMAGE_DIR auto-detect patched OK")

# ──────────────────────────────────────────────────────────────────────────────
# Patch B: Model load cell — _vis_dev/_emb_dev dùng _get_exec_dev
# ──────────────────────────────────────────────────────────────────────────────
OLD_DEV_DIAG = (
    "# Devices\n"
    "_vis_dev = next(model.transformer.visual.parameters()).device\n"
    "_emb_dev = model.transformer.wte.weight.device\n"
)
NEW_DEV_DIAG = (
    "# Devices (dùng _get_exec_dev để tránh meta tensor với device_map=auto)\n"
    "_vis_dev = _get_exec_dev(model.transformer.visual)\n"
    "_emb_dev = _get_exec_dev(model.transformer.wte)\n"
)

load_cell = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "AutoModelForCausalLM.from_pretrained" in src and "device_map" in src:
        load_cell = (i, cell)
        break

if load_cell is None:
    sys.exit("ERROR: model load cell not found")

i_load, cell_load = load_cell
src_load = "".join(cell_load["source"])

if "_get_exec_dev(model.transformer.visual)" in src_load:
    print("Model load cell: _get_exec_dev already used, skip")
elif OLD_DEV_DIAG in src_load:
    src_load = src_load.replace(OLD_DEV_DIAG, NEW_DEV_DIAG)
    nb["cells"][i_load]["source"] = [src_load]
    print("Model load cell: _vis_dev/_emb_dev patched to _get_exec_dev OK")
else:
    # Try a simpler substring
    old2 = "_vis_dev = next(model.transformer.visual.parameters()).device\n_emb_dev = model.transformer.wte.weight.device\n"
    if old2 in src_load:
        new2 = "_vis_dev = _get_exec_dev(model.transformer.visual)\n_emb_dev = _get_exec_dev(model.transformer.wte)\n"
        src_load = src_load.replace(old2, new2)
        nb["cells"][i_load]["source"] = [src_load]
        print("Model load cell: _vis_dev/_emb_dev patched (simple variant)")
    else:
        print(f"WARNING: could not patch model load cell; OLD_DEV_DIAG not found. Cell:\n{src_load[:400]}")

# ──────────────────────────────────────────────────────────────────────────────
# Patch C: Notebook metadata — datasetDataSources
# ──────────────────────────────────────────────────────────────────────────────
meta = nb.get("metadata", {})
kernel_info = meta.get("kernelspec", {})
kaggle_meta = meta.get("kaggle", {})

# Update or add dataset sources
new_sources = [
    {
        "sourceType": "DATASET",
        "sourceId": "jeffaudi/coco-2014-dataset-for-yolov3",
        "datasetId": "coco-2014-dataset-for-yolov3",
    }
]

old_sources = kaggle_meta.get("dataSources", [])
if any("coco-2014-dataset-for-yolov3" in str(s) for s in old_sources):
    print("Metadata: jeffaudi dataset already in dataSources, skip")
else:
    # Remove old coco-2014-val source, add jeffaudi
    filtered = [s for s in old_sources if "coco-2014-val" not in str(s)]
    filtered.extend(new_sources)
    kaggle_meta["dataSources"] = filtered
    meta["kaggle"] = kaggle_meta
    nb["metadata"] = meta
    print("Metadata: dataSources updated to jeffaudi/coco-2014-dataset-for-yolov3")

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"Saved: {NB}")
