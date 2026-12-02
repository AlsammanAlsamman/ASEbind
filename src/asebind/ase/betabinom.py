"""Beta-binomial test of allelic imbalance between the two copies of a gene (cases vs controls).

Data: per person, ``k`` reads on the copy of interest (e.g. the risk copy) out of ``n`` reads on both copies,
summed over that person's usable heterozygous SNVs. Cases (heterozygous for the variant) have mean fraction p;
controls (homozygous for it, with heterozygous SNVs elsewhere in the gene) have p = 0.5 and pin the
overdispersion. One rho is shared by cases and controls of a group.

    logL(k, n | p, rho) = ln C(n, k) + ln B(k + a, n - k + b) - ln B(a, b),
    a = p (1 - rho) / rho,  b = (1 - p)(1 - rho) / rho

p-hat maximises the profile likelihood (rho refitted at every p, on a grid then refined); the test of 50:50 is a
likelihood-ratio test with 1 df; the 95% CI is the profile interval (logL >= max - 1.92).

Reference-allele bias (I-22): at the SNV level a per-observation null fraction ``q`` (the share of reads expected
on the copy of interest when there is no imbalance, e.g. estimated from controls' REF share at that SNV) enters
as an offset: mean = expit(logit(p) + logit(q)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit, gammaln, logit

LOGIT_RHO_BOUNDS = (-12.0, 4.0)


def loglik(k: np.ndarray, n: np.ndarray, mean: np.ndarray | float, rho: float) -> float:
    k, n = np.asarray(k, float), np.asarray(n, float)
    mean = np.clip(np.broadcast_to(mean, k.shape), 1e-9, 1 - 1e-9)
    s = (1 - rho) / rho
    a, b = mean * s, (1 - mean) * s
    lc = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return float(np.sum(lc + betaln(k + a, n - k + b) - betaln(a, b)))


@dataclass
class Data:
    k_case: np.ndarray
    n_case: np.ndarray
    k_ctrl: np.ndarray
    n_ctrl: np.ndarray
    q_case: np.ndarray | None = None  # null fraction per case observation (reference-bias offset)
    q_ctrl: np.ndarray | None = None


def _means(d: Data, p: float) -> tuple[np.ndarray, np.ndarray]:
    mc = (
        np.full(len(d.k_case), p)
        if d.q_case is None
        else expit(logit(p) + logit(np.clip(d.q_case, 1e-06, 1 - 1e-06)))
    )
    mk = np.full(len(d.k_ctrl), 0.5) if d.q_ctrl is None else np.clip(d.q_ctrl, 1e-6, 1 - 1e-6)
    return mc, mk


def profile(d: Data, p: float, rho: float | None = None) -> tuple[float, float]:
    """(max over rho of logL at this p, that rho); with ``rho`` given, logL at that rho."""
    mc, mk = _means(d, p)

    def nll(lr: float) -> float:
        r = float(expit(lr))
        return -(loglik(d.k_case, d.n_case, mc, r) + loglik(d.k_ctrl, d.n_ctrl, mk, r))

    if rho is not None:
        return -nll(float(logit(rho))), rho
    res = minimize_scalar(nll, bounds=LOGIT_RHO_BOUNDS, method="bounded", options={"xatol": 1e-6})
    return -float(res.fun), float(expit(res.x))


@dataclass
class Fit:
    p: float
    rho: float
    rho0: float
    loglik: float
    loglik0: float
    chi2: float
    pvalue: float
    ci_low: float
    ci_high: float
    grid: pd.DataFrame

    @property
    def fold(self) -> float:
        return self.p / (1 - self.p)


def fit(d: Data, step: float = 0.005, lo: float = 0.02, hi: float = 0.98, rho: float | None = None) -> Fit:
    grid = np.round(np.arange(lo, hi + step / 2, step), 6)
    prof = [profile(d, float(p), rho) for p in grid]
    ll = np.array([x[0] for x in prof])
    i = int(ll.argmax())
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(
        lambda p: -profile(d, p, rho)[0], bounds=(a, b), method="bounded", options={"xatol": 1e-7}
    )
    p_hat = float(res.x) if -res.fun >= ll[i] else float(grid[i])
    ll_hat, rho_hat = profile(d, p_hat, rho)
    ll0, rho0 = profile(d, 0.5, rho)
    chi2 = max(0.0, 2 * (ll_hat - ll0))
    inside = grid[ll >= ll_hat - stats.chi2.ppf(0.95, 1) / 2]
    return Fit(
        p=p_hat,
        rho=rho_hat,
        rho0=rho0,
        loglik=ll_hat,
        loglik0=ll0,
        chi2=chi2,
        pvalue=float(stats.chi2.sf(chi2, 1)),
        ci_low=float(inside.min()),
        ci_high=float(inside.max()),
        grid=pd.DataFrame({"p": grid, "loglik": ll, "rho": [x[1] for x in prof]}),
    )


def per_person(counts: pd.DataFrame, min_snv_reads: int = 5, min_person_reads: int = 10) -> pd.DataFrame:
    """Sum a long table (sample, k, n [, population, role]) over SNVs: SNVs with < ``min_snv_reads`` reads and
    people with < ``min_person_reads`` reads are dropped."""
    c = counts[counts["n"] >= min_snv_reads]
    keys = [x for x in ("sample", "population", "role") if x in c.columns]
    g = c.groupby(keys, as_index=False)[["k", "n"]].sum()
    g = g[g["n"] >= min_person_reads].reset_index(drop=True)
    g["fraction"] = g["k"] / g["n"]
    g["log2_ratio"] = np.log2((g["k"] + 0.5) / (g["n"] - g["k"] + 0.5))
    return g


def test_group(people: pd.DataFrame, rho: float | None = None, step: float = 0.005) -> dict:
    """Beta-binomial LRT plus the direction (sign) test and Wilcoxon on the cases' log2 ratios."""
    case = people[people["role"] == "case"]
    ctrl = people[people["role"] == "control"]
    d = Data(case["k"].to_numpy(), case["n"].to_numpy(), ctrl["k"].to_numpy(), ctrl["n"].to_numpy())
    f = fit(d, step=step, rho=rho)
    higher = int((case["k"] > case["n"] - case["k"]).sum())
    out = {
        "cases": len(case),
        "controls": len(ctrl),
        "case_reads_copy": int(case["k"].sum()),
        "case_reads_other": int((case["n"] - case["k"]).sum()),
        "pooled_share": float(case["k"].sum() / case["n"].sum()) if len(case) else np.nan,
        "p_hat": f.p,
        "rho_hat": f.rho,
        "rho0": f.rho0,
        "chi2": f.chi2,
        "p_value": f.pvalue,
        "ci_low": f.ci_low,
        "ci_high": f.ci_high,
        "fold": f.fold,
        "cases_copy_higher": higher,
        "p_direction": float(stats.binomtest(higher, len(case), 0.5).pvalue) if len(case) else np.nan,
    }
    lr = (
        case["log2_ratio"].to_numpy()
        if "log2_ratio" in case
        else np.log2((case["k"] + 0.5) / (case["n"] - case["k"] + 0.5))
    )
    out["p_wilcoxon"] = float(stats.wilcoxon(lr).pvalue) if len(lr) > 1 and np.any(lr != 0) else np.nan
    return out


def run(counts: pd.DataFrame, by: str | None = "population", **kw) -> pd.DataFrame:
    """All people together (``ALL``), then each value of ``by`` (each group with its own fitted rho)."""
    people = per_person(counts, kw.pop("min_snv_reads", 5), kw.pop("min_person_reads", 10))
    rows = [{"group": "ALL", **test_group(people, **kw)}]
    if by and by in people.columns:
        for g, d in people.groupby(by):
            rows.append({"group": str(g), **test_group(d, **kw)})
    return pd.DataFrame(rows)
