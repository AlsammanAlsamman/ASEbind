import io
import tarfile

import numpy as np
import pandas as pd
import pytest

from asebind.model import features as F
from asebind.resources.ancestral import Ancestral, ancestral_features
from asebind.resources.fetch import FetchError, safe_untar


def _tar(path, members):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_safe_untar(tmp_path):
    ok = tmp_path / "ok.tar.gz"
    _tar(ok, [("anc/homo_sapiens_ancestor_1.fa", b">ANCESTOR_for_chromosome:GRCh38:1:1:8:1\nACGTacgt\n")])
    out = tmp_path / "out"
    out.mkdir()
    assert safe_untar(ok, out) == ["anc/homo_sapiens_ancestor_1.fa"]
    bad = tmp_path / "bad.tar.gz"
    _tar(bad, [("../evil.txt", b"x")])
    with pytest.raises(FetchError):
        safe_untar(bad, out)
    link = tmp_path / "link.tar.gz"
    with tarfile.open(link, "w:gz") as tf:
        ti = tarfile.TarInfo("anc/l")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(FetchError):
        safe_untar(link, out)


def test_ancestral_features(tmp_path):
    d = tmp_path / "homo_sapiens_ancestor_GRCh38"
    d.mkdir()
    # positions 1..8: A C G T a c g t ; position 9: N
    (d / "homo_sapiens_ancestor_2.fa").write_text(">ANCESTOR_for_chromosome:GRCh38:2:1:9:1\nACGTacgtN\n")
    anc = Ancestral(tmp_path)
    assert anc.base("chr2", 5) == "a" and anc.base("2", 1) == "A" and anc.base("chr3", 1) == ""
    rows = pd.DataFrame(
        {
            "chrom": ["chr2", "chr2", "chr2", "chr2", "chr2", "chr3"],
            "pos": [1, 2, 5, 6, 9, 1],
            "ref": ["A", "T", "A", "G", "A", "A"],
            "alt": ["G", "C", "C", "T", "G", "G"],
        }
    )
    f = ancestral_features(anc, rows)
    # ref ancestral (high), alt ancestral (high), ref ancestral (low), neither, unknown base, no chromosome file
    assert f["anc_dir"].tolist() == [1.0, -1.0, 0.5, 0.0, 0.0, 0.0]
    assert f["anc_known"].tolist() == [1.0, 1.0, 0.5, 0.0, 0.0, 0.0]
    flipped = ancestral_features(anc, rows.assign(ref=rows["alt"], alt=rows["ref"]))
    pd.testing.assert_frame_equal(F.swap(f), flipped)
    anc.close()
    assert np.isfinite(f.to_numpy()).all()
