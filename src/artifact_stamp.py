"""Write a JSON sidecar that records provenance for a pipeline output file."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_MAX_HASH_BYTES = 100 * 1024 * 1024  # skip files >100MB to avoid OOM


def _sha256_short(path) -> str | None:
    try:
        p = Path(path)
        if p.stat().st_size > _MAX_HASH_BYTES:
            return None
        return hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    except Exception:
        return None


def stamp_artifact(
    path,
    script: str,
    code_files=None,
    input_files=None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a .meta.json sidecar alongside *path* and return the metadata dict.

    Args:
        path:        the pipeline output file (e.g. labels.parquet).
        script:      repo-relative script that produced it.
        code_files:  list of source files (for content hash).
        input_files: list of input data files (for content hash).
        extra:       arbitrary key/value pairs to include.
    """
    meta: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": script,
        "output": str(path),
        "code_files": {
            str(f): _sha256_short(f) for f in (code_files or [])
        },
        "input_files": {
            str(f): _sha256_short(f) for f in (input_files or [])
        },
    }
    if extra:
        meta.update(extra)

    meta_path = Path(str(path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta
