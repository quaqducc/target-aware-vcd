#!/usr/bin/env python3
"""Restore the Google Drive backup of the VCD project into this repo.

The backup (see docs/handover/DATA_MANIFEST.md) is a folder of zips whose paths are
relative to the old workspace root, so ``Final Repo/<path>`` maps to ``<repo>/<path>``.
Google Drive re-packs folder downloads into ``VCD-<ts>-1-00N.zip`` wrappers and adds
``-00N`` suffixes to big files; both forms are accepted, as are already-unpacked files.

Usage:
    python scripts/restore_backup.py --backup-dir ~/Downloads/vcd-backup --dry-run
    python scripts/restore_backup.py --backup-dir ~/Downloads/vcd-backup --verify
    python scripts/restore_backup.py --backup-dir ... --only data_qwen_chat raw_logits

Stdlib only. Existing files with the same size are skipped unless --overwrite (size-only
check: a same-size file with different content is kept). Exit codes: 0 ok, 1 archive
missing, 2 checksum mismatch, 3 unsafe paths skipped.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# sha256 of the original backup files (docs/handover/DATA_MANIFEST.md, section 2)
SHA256 = {
    "data.zip": "6bf72763e9b940ab7057788a8fb2e7e3f0f354d9c2dee653e6ed75085dd398c1",
    "vcd_data_qwen_chat.zip": "1209c38361707d50d60ba54c8395935814fe8cbd89ce4fa351ff0404bd42ed25",
    "vcd_data_qwen2vl2b.zip": "07f7eb96f734bcbc822d482a5c91b5a9f2d8384faee6e58d7d0c7ff153089825",
    "vcd_data_small.zip": "c2b72655813ff594fabf39bf36bd063a8971380795f97c607ea2c4ec5d12bd78",
    "vcd_code.zip": "476abbc3343c3752f80924e3b3f07fd44f338e4eb925f4760f9154b8530679a9",
    "vcd_results.zip": "4393edf0dc002a91340ec1b9eb1ec8754a89a6ed7591ba96b44caed67bd622a6",
    "vcd_paper.zip": "71077b240dfb5724d4daf3d9ca6dd1fc29b5224e9dbfa8f8c81e2de1a987189f",
    "vcd_eval_sets.zip": "38f557ef5755b8dbb57a376a42ccd342c47e87bd301c50560d4c6a2525002a30",
    "qwen.zip": "7e4e259f3543f6a8a7675f3eff5541bf3c5a269794236d14c025fd244005e9f9",
    "result_vcd_final.zip": "083fb279c715fca63bbb60c2ee08a58afa0b942152dc0ea1795807e1c1ad0ce3",
    "vcd_logit_logs_v2_llava.zip": "85147d10744233df808491ae7de8047c466e08cff6003455402342100714a067",
}


@dataclass
class Rule:
    """Where the members of one backup archive go."""

    archive: str
    dest: str  # "repo", "paper" or "raw_logits"
    strip: str = ""  # prefix removed from member paths
    skip: tuple[str, ...] = ()  # member path prefixes that are not restored
    only: tuple[str, ...] = ()  # if set, restore only members under these prefixes
    subdir: str = ""  # extra sub-directory under dest
    unzip_nested: bool = False  # also unpack *.zip members after extraction
    copy_as: str = ""  # copy the archive itself to dest/<copy_as> instead of extracting


# Files that git already tracks are never taken from the backup (the backup copies have
# CRLF line endings and would show up as modified).
CATEGORIES: dict[str, list[Rule]] = {
    "eval_sets": [Rule("vcd_eval_sets.zip", "repo", strip="Final Repo/",
                       only=("Final Repo/eval_instances/", "Final Repo/eval_sets/images/"))],
    "results_extra": [Rule("vcd_results.zip", "repo", strip="Final Repo/",
                           only=("Final Repo/chair_strict.pkl", "Final Repo/outputs/"))],
    "data_small": [Rule("vcd_data_small.zip", "repo", strip="Final Repo/", skip=("data_extracted/",))],
    "data_qwen2vl2b": [Rule("vcd_data_qwen2vl2b.zip", "repo", strip="Final Repo/", unzip_nested=True)],
    "data_qwen_chat": [Rule("vcd_data_qwen_chat.zip", "repo", strip="Final Repo/")],
    "paper": [Rule("vcd_paper.zip", "paper")],
    # Inputs of the training pipelines, laid out like the old "Logit Logs Ver 2/" folder:
    # qwen.zip is read zipped by scripts/convert_qwen_for_lgvcd.py --zip, the LLaVA log is
    # read as plain JSONL by scripts/run_llava_pipeline.py --logit-file.
    "raw_logits": [
        Rule("qwen.zip", "raw_logits", copy_as="qwen.zip"),
        Rule("vcd_logit_logs_v2_llava.zip", "raw_logits", strip="Logit Logs Ver 2/"),
    ],
    # Older chunked logging run (20 LLaVA + 11 Qwen chunks); no current script reads it.
    "raw_chunks": [Rule("result_vcd_final.zip", "raw_logits", strip="result_vcd_final/", subdir="chunks")],
}
DEFAULT = ["eval_sets", "results_extra", "data_small", "data_qwen2vl2b", "paper"]
# data_qwen_chat (16 GB unpacked), raw_logits (~24 GB) and raw_chunks (32 GB) are opt-in.

_SUFFIX = re.compile(r"-\d{3}(?=\.(zip|bundle)$)")
_WRAPPER = re.compile(r"^VCD-\d{8}T\d{6}Z-\d+-\d{3}\.zip$")


def canonical(name: str) -> str:
    """'qwen-003.zip' -> 'qwen.zip'; other names unchanged."""
    return _SUFFIX.sub("", name)


@dataclass
class Source:
    path: Path  # file on disk
    member: str | None = None  # member inside a Drive wrapper zip, if any

    @contextlib.contextmanager
    def open(self):
        if self.member is None:
            with open(self.path, "rb") as f:
                yield f
        else:
            with zipfile.ZipFile(self.path) as z, z.open(self.member) as f:
                yield f

    def size(self) -> int:
        if self.member is None:
            return self.path.stat().st_size
        with zipfile.ZipFile(self.path) as z:
            return z.getinfo(self.member).file_size


def discover(backup_dir: Path) -> dict[str, Source]:
    """Map original file name -> where to read it. Plain files win over Drive wrappers."""
    files = sorted(p for p in backup_dir.rglob("*") if p.is_file())
    found: dict[str, Source] = {}
    for p in files:
        if not _WRAPPER.match(p.name):
            found.setdefault(canonical(p.name), Source(p))
    for p in files:
        if not _WRAPPER.match(p.name):
            continue
        try:
            with zipfile.ZipFile(p) as z:
                members = [m for m in z.namelist() if not m.endswith("/")]
        except zipfile.BadZipFile:
            print(f"warning: {p.name} is not a valid zip (incomplete download?), ignored", file=sys.stderr)
            continue
        for m in members:
            found.setdefault(canonical(Path(m).name), Source(p, m))
    return found


def sha256_of(src: Source) -> str:
    h = hashlib.sha256()
    with src.open() as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def safe_target(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        raise ValueError(f"unsafe path in archive: {rel}")
    return target


def copy_archive(src: Source, target: Path, overwrite: bool, dry_run: bool) -> tuple[int, int]:
    size = src.size()
    if target.exists() and target.stat().st_size == size and not overwrite:
        return 0, 1
    if dry_run:
        print(f"    would copy to {target}  ({size / 1e6:.1f} MB)")
        return 1, 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with src.open() as fin, open(target, "wb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 22)
    return 1, 0


@contextlib.contextmanager
def _seekable(src: Source, spool_dir: Path):
    """Yield a seekable file for src. A deflated member of a wrapper is spooled to a temp
    file first: zipfile emulates seek on it by re-decompressing, which is very slow on GBs."""
    if src.member is None:
        with src.open() as f:
            yield f
        return
    with zipfile.ZipFile(src.path) as z:
        stored = z.getinfo(src.member).compress_type == zipfile.ZIP_STORED
    if stored:
        with src.open() as f:
            yield f
        return
    spool_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=spool_dir) as tmp:
        with src.open() as f:
            shutil.copyfileobj(f, tmp, 1 << 22)
        tmp.seek(0)
        yield tmp


def extract(src: Source, rule: Rule, dest_root: Path, overwrite: bool, dry_run: bool) -> tuple[int, int, int]:
    """Returns (written, skipped, errors)."""
    if rule.copy_as:
        return (*copy_archive(src, dest_root / rule.copy_as, overwrite, dry_run), 0)
    written = skipped = errors = 0
    with _seekable(src, dest_root) as fobj, zipfile.ZipFile(fobj) as z:
        for info in z.infolist():
            name = info.filename
            if name.endswith("/") or any(name.startswith(s) for s in rule.skip):
                continue
            if rule.only and not any(name.startswith(s) for s in rule.only):
                continue
            rel = name[len(rule.strip):] if rule.strip and name.startswith(rule.strip) else name
            try:
                target = safe_target(dest_root, rel)
            except ValueError as e:
                print(f"    ERROR {e}", file=sys.stderr)
                errors += 1
                continue
            if target.exists() and target.stat().st_size == info.file_size and not overwrite:
                skipped += 1
            elif dry_run:
                written += 1
                print(f"    would write {target}  ({info.file_size / 1e6:.1f} MB)")
                continue
            else:
                written += 1
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as fin, open(target, "wb") as fout:
                    shutil.copyfileobj(fin, fout, 1 << 22)
            # also on re-runs, so an interrupted nested unpack gets finished
            if rule.unzip_nested and target.suffix == ".zip":
                w, s, e = extract(Source(target), Rule(target.name, "repo"), target.parent, overwrite, dry_run)
                written, skipped, errors = written + w, skipped + s, errors + e
    return written, skipped, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backup-dir", type=Path, required=True, help="folder with the downloaded backup files")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--paper-dir", type=Path, default=None, help="default: <repo-root>/../vcd-paper")
    ap.add_argument("--raw-logits-dir", type=Path, default=None, help="default: <repo-root>/data/raw_logits")
    ap.add_argument("--only", nargs="+", choices=sorted(CATEGORIES), default=None,
                    help=f"categories to restore (default: {' '.join(DEFAULT)})")
    ap.add_argument("--all", action="store_true", help="restore every category (needs ~110 GB free)")
    ap.add_argument("--verify", action="store_true", help="check sha256 of each archive before extracting")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    roots = {
        "repo": args.repo_root,
        "paper": args.paper_dir or args.repo_root.parent / "vcd-paper",
        "raw_logits": args.raw_logits_dir or args.repo_root / "data" / "raw_logits",
    }
    cats = sorted(CATEGORIES) if args.all else (args.only or DEFAULT)
    found = discover(args.backup_dir)
    if not found:
        print(f"no files found in {args.backup_dir}", file=sys.stderr)
        return 1

    missing = []
    total_errors = 0
    for cat in cats:
        print(f"[{cat}]")
        for rule in CATEGORIES[cat]:
            src = found.get(rule.archive)
            if src is None:
                print(f"  MISSING {rule.archive}")
                missing.append(rule.archive)
                continue
            where = f"{src.path.name}" + (f" -> {src.member}" if src.member else "")
            if args.verify and rule.archive in SHA256:
                ok = sha256_of(src) == SHA256[rule.archive]
                print(f"  sha256 {'OK' if ok else 'MISMATCH'}  {rule.archive}")
                if not ok:
                    return 2
            dest = roots[rule.dest] / rule.subdir if rule.subdir else roots[rule.dest]
            print(f"  {rule.archive} ({where}) -> {dest}")
            w, s, e = extract(src, rule, dest, args.overwrite, args.dry_run)
            total_errors += e
            print(f"    {'would write' if args.dry_run else 'wrote'} {w} file(s), skipped {s} existing"
                  + (f", {e} error(s)" if e else ""))
    if missing:
        print(f"\nmissing archives: {', '.join(missing)}", file=sys.stderr)
    if total_errors:
        print(f"{total_errors} unsafe archive member(s) were not restored", file=sys.stderr)
        return 3
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
