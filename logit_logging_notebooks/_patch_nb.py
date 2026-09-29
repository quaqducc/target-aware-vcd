import json

path = "log_logits_qwen_vl_chat.ipynb"
with open(path, encoding="utf-8") as f:
    nb = json.load(f)

cell = nb["cells"][2]
src = list(cell["source"])

new_src = []
for line in src:
    # Comment: update version rationale
    if line.startswith("# transformers==4.31.0"):
        new_src.append("# transformers>=4.35 dùng tokenizers>=0.14 có wheel Python 3.12 sẵn.\n")
        continue
    if line.startswith("# Qwen tokenizer dùng tiktoken"):
        new_src.append("# tokenizers==0.13.3 không có wheel py3.12 → không pin cứng nữa.\n")
        continue
    # Drop tokenizers pin entirely
    if '"tokenizers==0.13.3",' in line:
        continue
    # Bump transformers
    line = line.replace('"transformers==4.31.0",', '"transformers==4.37.0",')
    # Bump accelerate
    line = line.replace('"accelerate==0.21.0",', '"accelerate>=0.26.0",')
    # Loosen assert
    line = line.replace('startswith("4.31")', 'startswith("4.3")')
    new_src.append(line)

cell["source"] = new_src

with open(path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Patched. New install cell:")
print("".join(new_src))
