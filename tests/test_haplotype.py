import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from asebind import haplotype as H
from asebind.cli import cli
from tests.sim import simulate as S


def _sim(seed=0, **kw):
    return S.haplotype_units(np.random.default_rng(seed), **kw)


def test_score_follows_truth_with_roles():
    pred, hap, ase, roles = _sim()
    c, skipped = H.contributions(pred, hap, roles)
    assert skipped.empty
    _, summary = H.compare(H.scores(c), ase)
    s = summary.set_index("what")["value"]
    assert s["spearman score vs ASE log2 ratio"] > 0.8
    assert s["fraction concordant"] > 0.85
    # ignoring the roles (all activators) loses most of the signal
    _, s2 = H.compare(H.scores(H.contributions(pred, hap)[0]), ase)
    assert (
        s2.set_index("what")["value"]["spearman score vs ASE log2 ratio"]
        < s["spearman score vs ASE log2 ratio"]
    )


def test_other_copy_flips_the_score():
    pred, hap, _, roles = _sim(n_units=20)
    other = dict(zip(pred["id"], zip(pred["base_allele"], pred["effect_allele"], strict=True), strict=False))
    flipped = hap.assign(
        copy_allele=[
            b if a == e else e for a, (b, e) in zip(hap["copy_allele"], hap["id"].map(other), strict=True)
        ]
    )
    a = H.scores(H.contributions(pred, hap, roles)[0]).set_index("unit")["score"]
    b = H.scores(H.contributions(pred, flipped, roles)[0]).set_index("unit")["score"]
    assert np.allclose(a, -b)


def test_unorientable_variants_are_reported():
    pred, hap, _, _ = _sim(n_units=3)
    hap.loc[0, "copy_allele"] = "N"
    hap.loc[1, "id"] = "missing"
    c, skipped = H.contributions(pred, hap)
    assert set(skipped["reason"]) == {"no prediction", "copy allele is neither base nor effect allele"}
    assert "missing" not in set(c["id"]) and hap.loc[0, "id"] not in set(c["id"])


def test_distance_weight_and_p_hat_input():
    pred, hap, ase, roles = _sim(n_units=30)
    hap["distance"] = 1e9  # far away: weight ~0
    c, _ = H.contributions(pred, hap, roles, distance_scale=1e3)
    assert np.allclose(c["contribution"], 0)
    a = ase.assign(p_hat=1 / (1 + 2.0 ** -ase["log2_ratio"])).drop(columns="log2_ratio")
    u, _ = H.compare(H.scores(H.contributions(pred, hap.drop(columns="distance"), roles)[0]), a)
    assert np.allclose(u.sort_values("unit")["ase_log2_ratio"], ase.sort_values("unit")["log2_ratio"])
    with pytest.raises(ValueError, match="log2_ratio or p_hat"):
        H.compare(H.scores(c), ase.drop(columns="log2_ratio"))


def test_compare_cli(tmp_path):
    pred, hap, ase, roles = _sim(n_units=40)
    paths = {}
    for name, df in {"pred": pred, "hap": hap, "ase": ase, "roles": roles}.items():
        paths[name] = tmp_path / f"{name}.tsv"
        df.to_csv(paths[name], sep="\t", index=False)
    out = tmp_path / "cmp"
    r = CliRunner().invoke(
        cli,
        [
            "compare",
            "--predictions",
            str(paths["pred"]),
            "--haplotypes",
            str(paths["hap"]),
            "--ase",
            str(paths["ase"]),
            "--tf-roles",
            str(paths["roles"]),
            "--out",
            str(out),
        ],
    )
    assert r.exit_code == 0, r.output
    assert "fraction concordant" in r.output
    for f in (
        "compare_units.tsv",
        "compare_summary.tsv",
        "haplotype_scores.tsv",
        "compare.xlsx",
        "asebind_run.json",
    ):
        assert (out / f).exists()
    assert len(pd.read_csv(out / "compare_units.tsv", sep="\t")) == 40
