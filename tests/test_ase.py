"""ASE beta-binomial test on simulated counts with known truth (Phase 4)."""

import numpy as np
import pytest

from asebind.ase import betabinom as B
from tests.sim import simulate as S


def test_loglik_matches_scipy():
    from scipy import stats

    k, n, p, rho = np.array([3, 10, 0]), np.array([10, 12, 4]), 0.6, 0.05
    s = (1 - rho) / rho
    ref = stats.betabinom.logpmf(k, n, p * s, (1 - p) * s).sum()
    assert B.loglik(k, n, p, rho) == pytest.approx(ref)


def test_recovers_p_and_rho():
    c = S.ase_counts(np.random.default_rng(0), n_case=300, n_ctrl=200, p=0.62, rho=0.04, depth=60)
    r = B.run(c, by=None, step=0.01)
    row = r.iloc[0]
    assert row["p_hat"] == pytest.approx(0.62, abs=0.025)
    assert row["ci_low"] <= 0.62 <= row["ci_high"]  # grid-point interval
    assert row["p_value"] < 1e-6


def test_type_one_error_under_overdispersion():
    rng = np.random.default_rng(1)
    pvals = [
        B.run(S.ase_counts(rng, n_case=30, n_ctrl=20, p=0.5, rho=0.05), by=None, step=0.02).iloc[0]["p_value"]
        for _ in range(60)
    ]
    assert 0.0 <= np.mean(np.array(pvals) < 0.05) <= 0.15


def test_ignoring_overdispersion_would_inflate():
    """A binomial test on pooled reads (rho = 0) rejects far too often; the beta-binomial does not."""
    from scipy import stats

    rng = np.random.default_rng(2)
    bb, binom = [], []
    for _ in range(40):
        c = S.ase_counts(rng, n_case=30, n_ctrl=20, p=0.5, rho=0.08, depth=80)
        bb.append(B.run(c, by=None, step=0.02).iloc[0]["p_value"])
        case = c[c["role"] == "case"]
        binom.append(stats.binomtest(int(case["k"].sum()), int(case["n"].sum()), 0.5).pvalue)
    assert np.mean(np.array(binom) < 0.05) > np.mean(np.array(bb) < 0.05) + 0.2


def test_reference_bias_offset():
    """Strong REF bias with p = 0.6: the SNV-level offset model recovers p."""
    rng = np.random.default_rng(3)
    c = S.ase_counts(rng, n_case=200, n_ctrl=100, p=0.6, rho=0.02, depth=60, ref_share=0.65)
    case, ctrl = c[c["role"] == "case"], c[c["role"] == "control"]
    d = B.Data(
        case["k"].to_numpy(),
        case["n"].to_numpy(),
        ctrl["k"].to_numpy(),
        ctrl["n"].to_numpy(),
        q_case=case["q"].to_numpy(),
        q_ctrl=ctrl["q"].to_numpy(),
    )
    f = B.fit(d, step=0.01)
    assert f.p == pytest.approx(0.6, abs=0.03)


def test_population_groups():
    c = S.ase_counts(np.random.default_rng(4), n_case=60, n_ctrl=40, p=0.6)
    r = B.run(c, by="population", step=0.02)
    assert r["group"].tolist() == ["ALL", "POP0", "POP1"]
    assert r.loc[0, "cases"] == r.loc[1:, "cases"].sum()


def test_ase_cli(tmp_path):
    import pandas as pd
    from click.testing import CliRunner

    from asebind.cli import cli

    c = S.ase_counts(np.random.default_rng(5), n_case=20, n_ctrl=15, p=0.6)
    f = tmp_path / "counts.tsv"
    c.to_csv(f, sep="\t", index=False)
    res = CliRunner().invoke(cli, ["ase", str(f), "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    t = pd.read_csv(tmp_path / "o" / "ase_tests.tsv", sep="\t")
    assert t["group"].tolist()[0] == "ALL" and (tmp_path / "o" / "asebind_run.json").exists()
