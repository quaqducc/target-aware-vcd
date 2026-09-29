"""
Patch notebook để fix Error 4:
  TypeError: QWenLMHeadModel.forward() got an unexpected keyword argument 'images'

Root cause: Qwen-VL-Chat trên HuggingFace đã update modeling_qwen.py,
xóa `images` khỏi forward(). Model mới cần inject visual features
vào inputs_embeds tại vị trí <imgpad> tokens thay vì pass qua kwarg.

Changes:
  1. Cell 3 (utilities): thêm helper _make_inputs_embeds()
  2. Cell 9 (inference): đổi Step 0 forward call dùng inputs_embeds=
"""
import json, sys

NB = "log_logits_qwen_vl_chat.ipynb"
with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

# ──────────────────────────────────────────────────────────────────────────────
# Patch 1: Cell 3 — thêm _make_inputs_embeds trước print("Utilities loaded OK")
# ──────────────────────────────────────────────────────────────────────────────
HELPER = """\

# ── 7. Visual embed injection (Qwen-VL new API: forward() no longer takes images=) ─
def _make_inputs_embeds(model, inp_ids: "torch.Tensor", img_tensor: "torch.Tensor") -> "torch.Tensor":
    \"\"\"
    Build inputs_embeds with visual features injected at <imgpad> positions.
    Compatible with newer Qwen-VL-Chat where forward() removed the images= kwarg.
    img_tensor: [1, 3, H, W] float16 on visual encoder device.
    \"\"\"
    vis_dev = next(model.transformer.visual.parameters()).device
    emb_dev = model.transformer.wte.weight.device
    # Compute visual features via the model's own visual encoder
    vis = model.transformer.visual(img_tensor.to(vis_dev))   # [1, n_patches, D]
    vis = vis.to(emb_dev)
    # Base word embeddings
    emb = model.transformer.wte(inp_ids.to(emb_dev)).clone()  # [1, L, D]
    # Find <imgpad> positions and replace with visual features
    for tok_name in ["<imgpad>", "<img_pad>", "<image_pad>"]:
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if tid != tokenizer.unk_token_id:
            pos = (inp_ids[0] == tid).nonzero(as_tuple=True)[0]
            if pos.numel() > 0:
                n = min(pos.numel(), vis.shape[1])
                emb[0, pos[:n]] = vis[0, :n]
            break
    return emb


"""

src3 = "".join(nb["cells"][3]["source"])
MARKER = 'print("Utilities loaded OK")'
if MARKER not in src3:
    sys.exit("ERROR: marker not found in cell 3")
if "_make_inputs_embeds" in src3:
    print("Cell 3: _make_inputs_embeds already present, skip")
else:
    src3_new = src3.replace(MARKER, HELPER + MARKER)
    nb["cells"][3]["source"] = [src3_new]
    print("Cell 3: _make_inputs_embeds injected OK")

# ──────────────────────────────────────────────────────────────────────────────
# Patch 2: Cell 9 — đổi Step 0 forward call từ images= sang inputs_embeds=
# ──────────────────────────────────────────────────────────────────────────────
OLD_POS = """            out_pos = model(
                input_ids=inp_ids,
                attention_mask=attn_msk,
                images=clean_img,
                use_cache=True,
            )"""

NEW_POS = """            out_pos = model(
                inputs_embeds=_make_inputs_embeds(model, inp_ids, clean_img),
                attention_mask=attn_msk,
                use_cache=True,
            )"""

OLD_NEG = """            out_neg = model(
                input_ids=inp_ids,
                attention_mask=attn_msk,
                images=noisy_img,
                use_cache=True,
            )"""

NEW_NEG = """            out_neg = model(
                inputs_embeds=_make_inputs_embeds(model, inp_ids, noisy_img),
                attention_mask=attn_msk,
                use_cache=True,
            )"""

src9 = "".join(nb["cells"][9]["source"])

if "images=clean_img" not in src9 and "inputs_embeds=_make_inputs_embeds" in src9:
    print("Cell 9: already patched to inputs_embeds, skip")
elif "images=clean_img" not in src9:
    sys.exit("ERROR: expected pattern not found in cell 9")
else:
    if OLD_POS not in src9:
        sys.exit(f"ERROR: OLD_POS block not found in cell 9.\nLooking for:\n{OLD_POS}")
    if OLD_NEG not in src9:
        sys.exit(f"ERROR: OLD_NEG block not found in cell 9.")
    src9_new = src9.replace(OLD_POS, NEW_POS).replace(OLD_NEG, NEW_NEG)
    # Also update the design comment at top (cosmetic only)
    src9_new = src9_new.replace(
        "#   Step 0: model(full_prompt, images=clean) → pos_pkv, pos_logits\n"
        "#           model(full_prompt, images=noisy) → neg_pkv, neg_logits\n",
        "#   Step 0: model(inputs_embeds=embeds_clean) → pos_pkv, pos_logits\n"
        "#           model(inputs_embeds=embeds_noisy) → neg_pkv, neg_logits\n",
    )
    # Update inline comment about images= kwarg
    src9_new = src9_new.replace(
        "        # <img>path</img> → tokenizer nhận dạng span ảnh.\n"
        "        # Khi images=tensor được truyền vào forward(), model dùng tensor đó\n"
        "        # thay vì đọc file từ path.\n",
        "        # <img>path</img> → tokenizer tạo <imgpad> tokens.\n"
        "        # _make_inputs_embeds() inject visual features vào embedding tại\n"
        "        # vị trí <imgpad>, bypass images= kwarg (bị xóa trong Qwen mới).\n",
    )
    nb["cells"][9]["source"] = [src9_new]
    print("Cell 9: Step 0 patched to inputs_embeds= OK")

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Saved:", NB)
