"""Checks scripts/restore_backup.py against a tiny fake Drive download."""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import restore_backup as rb  # noqa: E402


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_restore_from_drive_wrapper(tmp_path):
    nested = _zip_bytes({"qwen2vl2b_logits_part_001.jsonl": b'{"step": 0}\n'})
    eval_sets = _zip_bytes({
        "Final Repo/eval_instances/captions_val2014.json": b"{}",
        "Final Repo/eval_sets/n500/questions_500.jsonl": b"tracked in git\r\n",
    })
    data_q = _zip_bytes({
        "Final Repo/data/qwen2vl2b/answers.jsonl": b"{}\n",
        "Final Repo/data/qwen2vl2b/qwen2vl2b_logits_part_001.zip": nested,
    })
    small = _zip_bytes({"Final Repo/data/llava/labels.parquet": b"x", "data_extracted/data/a.jsonl": b"y"})
    backup = tmp_path / "dl"
    backup.mkdir()
    # Drive folder download: each original file wrapped in VCD-<ts>-1-00N.zip under VCD/
    for i, (name, data) in enumerate([("vcd_eval_sets.zip", eval_sets), ("vcd_data_qwen2vl2b.zip", data_q),
                                      ("vcd_data_small.zip", small)], start=1):
        (backup / f"VCD-20261127T140926Z-1-00{i}.zip").write_bytes(_zip_bytes({f"VCD/{name}": data}))
    # big file downloaded on its own with a -00N suffix
    (backup / "qwen-003.zip").write_bytes(_zip_bytes({"qwen_vcd_logits.jsonl": b"{}\n"}))

    repo = tmp_path / "repo"
    rc = rb.main(["--backup-dir", str(backup), "--repo-root", str(repo),
                  "--only", "eval_sets", "data_qwen2vl2b", "data_small", "raw_logits"])

    assert rc == 1  # the llava v2 log is missing from the fake backup
    assert (repo / "eval_instances/captions_val2014.json").exists()
    assert not (repo / "eval_sets/n500/questions_500.jsonl").exists()  # git-tracked files are left alone
    assert (repo / "data/qwen2vl2b/answers.jsonl").exists()
    assert (repo / "data/qwen2vl2b/qwen2vl2b_logits_part_001.jsonl").read_bytes() == b'{"step": 0}\n'
    assert (repo / "data/llava/labels.parquet").exists()
    assert not (repo / "data_extracted").exists()
    assert zipfile.is_zipfile(repo / "data/raw_logits/qwen.zip")  # copied, not unpacked


def test_canonical_names():
    assert rb.canonical("qwen-003.zip") == "qwen.zip"
    assert rb.canonical("vcd_root_repo_full_history-007.bundle") == "vcd_root_repo_full_history.bundle"
    assert rb.canonical("vcd_code.zip") == "vcd_code.zip"


def test_rerun_finishes_nested_unzip_and_is_idempotent(tmp_path):
    nested = _zip_bytes({"part_001.jsonl": b"{}\n"})
    backup = tmp_path / "dl"
    backup.mkdir()
    (backup / "vcd_data_qwen2vl2b.zip").write_bytes(
        _zip_bytes({"Final Repo/data/qwen2vl2b/part_001.zip": nested}))
    repo = tmp_path / "repo"
    args = ["--backup-dir", str(backup), "--repo-root", str(repo), "--only", "data_qwen2vl2b"]
    assert rb.main(args) == 0
    unpacked = repo / "data/qwen2vl2b/part_001.jsonl"
    unpacked.unlink()  # simulate a run killed during the nested unpack
    assert rb.main(args) == 0
    assert unpacked.exists()


def test_unsafe_member_is_skipped(tmp_path):
    backup = tmp_path / "dl"
    backup.mkdir()
    (backup / "vcd_data_small.zip").write_bytes(
        _zip_bytes({"Final Repo/data/ok.txt": b"x", "Final Repo/../../evil.txt": b"x"}))
    repo = tmp_path / "repo"
    rc = rb.main(["--backup-dir", str(backup), "--repo-root", str(repo), "--only", "data_small"])
    assert rc == 3
    assert (repo / "data/ok.txt").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_plain_file_wins_over_wrapper(tmp_path):
    backup = tmp_path / "dl"
    backup.mkdir()
    (backup / "VCD-20261127T140926Z-1-001.zip").write_bytes(_zip_bytes({"VCD/vcd_code.zip": b"old"}))
    (backup / "vcd_code.zip").write_bytes(b"new")
    src = rb.discover(backup)["vcd_code.zip"]
    assert src.member is None and src.path.name == "vcd_code.zip"
