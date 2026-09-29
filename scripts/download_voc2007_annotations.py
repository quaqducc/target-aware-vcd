#!/usr/bin/env python3
"""
Stream-download VOC2007 test tar and extract ONLY Annotations/ + ImageSets/.
Skips all JPEG images — saves ~10 MB instead of 432 MB.

Output: <voc_root>/VOCdevkit/VOC2007/  (Annotations/ + ImageSets/ only)
"""
import sys
import tarfile
import io
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("pip install requests")

URL      = "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"
OUT_DIR  = Path(__file__).resolve().parents[1] / "voc_data"
PREFIXES = ("VOCdevkit/VOC2007/Annotations/", "VOCdevkit/VOC2007/ImageSets/")

OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Streaming {URL}")
print(f"Extracting to {OUT_DIR}  (only Annotations/ + ImageSets/)\n")

resp = requests.get(URL, stream=True, timeout=60)
resp.raise_for_status()

total   = int(resp.headers.get("content-length", 0))
chunk_n = 0
buf     = io.BytesIO()

# tarfile.open needs a seekable stream OR we can feed chunks via fileobj
# We use a pipe-style approach: download chunk → feed to tarfile
# tarfile supports streaming with fileobj that has read()

class _StreamWrapper:
    """Wraps a requests streaming response so tarfile can read from it."""
    def __init__(self, response):
        self._iter  = response.iter_content(chunk_size=256 * 1024)
        self._buf   = b""
        self._pos   = 0
        self._total = 0

    def read(self, n=-1):
        if n == -1:
            chunks = [self._buf]
            for c in self._iter:
                chunks.append(c)
            data = b"".join(chunks)
            self._buf  = b""
            self._total += len(data)
            return data
        while len(self._buf) < n:
            try:
                self._buf += next(self._iter)
            except StopIteration:
                break
        out = self._buf[:n]
        self._buf = self._buf[n:]
        self._total += len(out)
        if self._total % (50 * 1024 * 1024) < len(out):
            mb = self._total / 1024 / 1024
            tot_mb = total / 1024 / 1024 if total else "?"
            print(f"  ... {mb:.0f} MB / {tot_mb:.0f} MB downloaded")
        return out

    def tell(self):
        return self._pos

    def seek(self, *_):
        raise io.UnsupportedOperation("seek")


extracted = 0
skipped   = 0

with tarfile.open(fileobj=_StreamWrapper(resp), mode="r|") as tar:
    for member in tar:
        if not any(member.name.startswith(p) for p in PREFIXES):
            skipped += 1
            continue
        dest = OUT_DIR / member.name
        if member.isdir():
            dest.mkdir(parents=True, exist_ok=True)
        elif member.isfile():
            dest.parent.mkdir(parents=True, exist_ok=True)
            f = tar.extractfile(member)
            if f:
                dest.write_bytes(f.read())
                extracted += 1
                if extracted % 500 == 0:
                    print(f"  extracted {extracted} files ...")

print(f"\nDone. Extracted {extracted} files, skipped {skipped}.")
print(f"VOC root: {OUT_DIR / 'VOCdevkit' / 'VOC2007'}")
