import hashlib
import json

from asebind.config import resolve
from asebind.runrecord import build_record, sha256, write_record
from asebind.tools import ResolvedTool


def test_record_contents(tmp_path):
    res = tmp_path / "motifs.txt"
    res.write_bytes(b"ACGT\n")
    rc = resolve(environ={}, cwd=tmp_path, home=tmp_path, sets=["model.name=m1"])
    tool = ResolvedTool("fimo", True, "PATH", "/bin/fimo", version="5.1.1")
    rec = build_record(["asebind", "predict"], rc, [tool], [res])
    assert rec["config"]["model"]["name"] == "m1"
    assert rec["config_sources"] == {"model.name": "cli"}
    assert rec["tools"][0]["version"] == "5.1.1"
    assert rec["resources"][0]["sha256"] == hashlib.sha256(b"ACGT\n").hexdigest()
    path = write_record(tmp_path / "out", rec)
    assert json.loads(path.read_text())["command"] == ["asebind", "predict"]


def test_sha256_streams(tmp_path):
    p = tmp_path / "big.bin"
    p.write_bytes(b"x" * (3 << 20))
    assert sha256(p, chunk=1 << 16) == hashlib.sha256(b"x" * (3 << 20)).hexdigest()


def test_folder_resource(tmp_path):
    from asebind.runrecord import resource_entry

    d = tmp_path / "TF"
    d.mkdir()
    (d / "a.tsv").write_bytes(b"x\n")
    (d / "b.tsv").write_bytes(b"yy\n")
    e = resource_entry(d)
    assert e["kind"] == "folder" and e["files"] == 2 and e["bytes"] == 5
    (d / "b.tsv").write_bytes(b"yyy\n")
    assert resource_entry(d)["listing_sha256"] != e["listing_sha256"]
