import numpy as np
import pandas as pd

from asebind import finemap as FM
from asebind import mpra


def test_bh_known_values():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    q = mpra.bh(p)
    assert np.isnan(q[3])
    assert np.allclose(q[[0, 2, 1, 4]], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def _mpra(seed=0, n=300, frac_emvar=0.2):
    rng = np.random.default_rng(seed)
    plasmid = [f"P{i}" for i in range(5)]
    rna = [f"R{i}" for i in range(6)]
    rows, pairs, truth = [], [], {}
    for v in range(n):
        active = rng.random() < 0.7
        em = active and rng.random() < frac_emvar
        truth[f"v{v}"] = em
        base = rng.uniform(50, 300)
        for allele in ("A", "B"):
            eff = (2.0 if active else 0.0) + (1.5 if em and allele == "B" else 0.0)
            dna = rng.poisson(base, len(plasmid))
            r = rng.poisson(base * 2**eff * rng.lognormal(0, 0.15, len(rna)))
            rows.append(pd.Series(np.r_[dna, r], index=plasmid + rna, name=f"v{v}_{allele}"))
        pairs.append({"variant": f"v{v}", "orientation": "fwd", "oligo1": f"v{v}_A", "oligo2": f"v{v}_B"})
    return pd.DataFrame(rows), pd.DataFrame(pairs), plasmid, rna, truth


def test_skew_recovers_emvars():
    counts, pairs, plasmid, rna, truth = _mpra()
    res = mpra.skew(counts, pairs, plasmid, rna).set_index("variant")
    t = pd.Series(truth).reindex(res.index)
    assert res.loc[t, "emvar"].mean() > 0.9  # power
    assert res.loc[~t, "emvar"].mean() < 0.05  # false positives
    assert (res.loc[t & res["emvar"], "log2_skew"] > 0).all()  # allele B up


def _loci(seed=0, n_loci=200, size=8, score_info=0.6):
    rng = np.random.default_rng(seed)
    rows = []
    for loc in range(n_loci):
        causal = rng.integers(size)
        base_z = rng.normal(5, 1)
        for i in range(size):
            z = (
                base_z + rng.normal(0, 0.7) + (0.4 if i == causal else 0.0)
            )  # LD: similar z, causal slightly higher
            s = np.clip((score_info if i == causal else 0.0) + rng.uniform(0, 0.5), 0, 1)
            rows.append({"locus": f"L{loc}", "chrom": str(loc % 5), "emvar": i == causal, "z": z, "score": s})
    d = pd.DataFrame(rows)
    d["log_abf"] = FM.log_abf(d["z"], n=373)
    return d


def test_pip_sums_to_one_and_prior_helps():
    d = _loci()
    p0, p4 = FM.pip(d, 0.0), FM.pip(d, 4.0)
    assert np.allclose(pd.Series(p0).groupby(d["locus"]).sum(), 1)
    m0 = FM.rank_metrics(d.assign(p=p0), "p")
    m4 = FM.rank_metrics(d.assign(p=p4), "p")
    assert m4["auprc"] > m0["auprc"] + 0.1 and m4["top1"] > m0["top1"]
    lam, table = FM.choose_lambda(d, [0, 1, 2, 4, 8])
    assert lam > 0 and len(table) == 5


def test_uninformative_score_picks_no_prior():
    d = _loci(score_info=0.0)
    FM.choose_lambda(d, [0, 2, 8])
    m0 = FM.rank_metrics(d.assign(p=FM.pip(d, 0)), "p")
    m8 = FM.rank_metrics(d.assign(p=FM.pip(d, 8)), "p")
    assert m8["auprc"] <= m0["auprc"] + 0.02
    assert FM.z_from_p(np.array([0.05]), np.array([-1]))[0] < -1.9
