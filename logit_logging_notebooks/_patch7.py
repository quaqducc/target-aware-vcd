"""
Fix Error 5: NotImplementedError: Cannot copy out of meta tensor; no data!

Root cause: device_map="auto" khiến một số module params ở "meta" device
(lazy-loaded placeholder). next(visual.parameters()).device → "meta"
→ img_tensor.to("meta") → accelerate hook cố move meta tensor → crash.

Fix:
  1. Thêm _get_exec_dev() vào utilities — lấy execution_device từ accelerate
     hook, không từ .parameters() hay .weight.device
  2. Cập nhật _make_inputs_embeds dùng _get_exec_dev
  3. Cập nhật cell 9: _vis_dev, _emb_dev dùng _get_exec_dev
  4. Thêm diagnostic print device map sau model load (cell 8)
"""
import json, sys

NB = "log_logits_qwen_vl_chat.ipynb"
with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

# ──────────────────────────────────────────────────────────────────────────────
# Patch A: Cell 3 — thêm _get_exec_dev, sửa _make_inputs_embeds
# ──────────────────────────────────────────────────────────────────────────────
GET_EXEC_DEV = """\
# ── 7b. Accelerate-safe device detection ─────────────────────────────────────
def _get_exec_dev(module: "torch.nn.Module") -> "torch.device":
    \"\"\"
    Get actual execution device for a module even when device_map="auto" leaves
    parameters as meta tensors. Checks accelerate hook first, then real params.
    \"\"\"
    # accelerate attaches _hf_hook with .execution_device after from_pretrained
    if hasattr(module, "_hf_hook") and getattr(module._hf_hook, "execution_device", None) is not None:
        return torch.device(module._hf_hook.execution_device)
    # Fallback: first non-meta parameter
    for p in module.parameters():
        if p.device.type != "meta":
            return p.device
    # Last resort: cuda:0 (visual encoder always lands here on T4×2)
    return torch.device("cuda:0")


"""

src3 = "".join(nb["cells"][3]["source"])

# Insert _get_exec_dev before _make_inputs_embeds
if "_get_exec_dev" in src3:
    print("Cell 3: _get_exec_dev already present, skip insert")
else:
    src3 = src3.replace(
        "# ── 7. Visual embed injection",
        GET_EXEC_DEV + "# ── 7. Visual embed injection",
    )
    print("Cell 3: _get_exec_dev injected OK")

# Fix _make_inputs_embeds: replace meta-unsafe device detection
OLD_VIS_DEV = "    vis_dev = next(model.transformer.visual.parameters()).device\n    emb_dev = model.transformer.wte.weight.device\n"
NEW_VIS_DEV = "    vis_dev = _get_exec_dev(model.transformer.visual)\n    emb_dev = _get_exec_dev(model.transformer.wte)\n"
if OLD_VIS_DEV in src3:
    src3 = src3.replace(OLD_VIS_DEV, NEW_VIS_DEV)
    print("Cell 3: _make_inputs_embeds device detection patched OK")
elif NEW_VIS_DEV in src3:
    print("Cell 3: _make_inputs_embeds already patched, skip")
else:
    sys.exit("ERROR: could not find device detection block in _make_inputs_embeds")

nb["cells"][3]["source"] = [src3]

# ──────────────────────────────────────────────────────────────────────────────
# Patch B: Cell 9 — fix _vis_dev / _emb_dev assignment
# ──────────────────────────────────────────────────────────────────────────────
src9 = "".join(nb["cells"][9]["source"])

OLD_DEV9 = "_vis_dev = next(model.transformer.visual.parameters()).device\n_emb_dev = model.transformer.wte.weight.device\n"
NEW_DEV9 = (
    "_vis_dev = _get_exec_dev(model.transformer.visual)\n"
    "_emb_dev = _get_exec_dev(model.transformer.wte)\n"
    'print(f"[device] vis={_vis_dev}  emb={_emb_dev}")\n'
)
if OLD_DEV9 in src9:
    src9 = src9.replace(OLD_DEV9, NEW_DEV9)
    print("Cell 9: _vis_dev/_emb_dev assignment patched OK")
elif "_get_exec_dev(model.transformer.visual)" in src9:
    print("Cell 9: device assignment already patched, skip")
else:
    sys.exit(f"ERROR: could not find device assignment block in cell 9.\nLooking for:\n{OLD_DEV9!r}")

nb["cells"][9]["source"] = [src9]

# ──────────────────────────────────────────────────────────────────────────────
# Patch C: Cell 8 — print hf_device_map after model load (diagnostic)
# ──────────────────────────────────────────────────────────────────────────────
src8 = "".join(nb["cells"][8]["source"])
DIAG_MARKER = 'print("Model + tokenizer loaded OK")'
DIAG_INSERT = (
    'if hasattr(model, "hf_device_map"):\n'
    '    print("Device map:", {k: v for k, v in model.hf_device_map.items() if "visual" in k or "wte" in k or k == ""})\n'
)
if "hf_device_map" in src8:
    print("Cell 8: device map diagnostic already present, skip")
elif DIAG_MARKER in src8:
    src8 = src8.replace(DIAG_MARKER, DIAG_INSERT + DIAG_MARKER)
    nb["cells"][8]["source"] = [src8]
    print("Cell 8: device map diagnostic injected OK")
else:
    print(f"Cell 8: marker {DIAG_MARKER!r} not found — skip diagnostic")

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Saved:", NB)
