import numpy as np
import pandas as pd

from asebind.model import features as F
from asebind.model.train import ALL_FEATURES, model_features
from asebind.resources.conservation import conservation_features


class FakeBigWig:
    """pyBigWig-like track: value at 0-based position i is i / 100 on chr1 (length 100), nothing elsewhere."""

    def chroms(self):
        return {"chr1": 100}

    def values(self, chrom, start, end, numpy=True):
        v = np.arange(start, end) / 100.0
        v[(np.arange(start, end) % 10) == 0] = np.nan  # gaps in the track
        return v


def test_conservation_features():
    rows = pd.DataFrame(
        {
            "chrom": ["chr1", "1", "chr1", "chr2", "chr1"],
            "pos": [
                50,
                50,
                95,
                50,
                50,
            ],  # same SNP twice (one without 'chr'), chromosome end, absent chromosome
            "d_lp": [2.0, -2.0, 1.0, 1.0, 0.0],
        }
    )
    f = conservation_features({"p241": FakeBigWig()}, rows)
    assert list(f.columns) == F.CONSERVATION_FEATURES
    assert np.isclose(f.loc[0, "p241_snp"], 0.49) and np.isclose(f.loc[1, "p241_snp"], 0.49)
    window = np.array([i for i in range(46, 53) if i % 10]) / 100  # gaps (NaN) are left out of the mean
    assert np.isclose(f.loc[0, "p241_w7"], window.mean())
    assert np.isnan(f.loc[2, "p241_snp"]) and np.isnan(f.loc[3, "p241_snp"])
    assert np.isnan(f["p100_snp"]).all()  # track not given
    assert np.isclose(f.loc[0, "cons_d_lp"], 2.0 * 0.49) and np.isclose(f.loc[1, "cons_d_lp"], -2.0 * 0.49)
    # a swap negates d_lp and with it cons_d_lp; everything else is symmetric
    sw = F.swap(pd.concat([rows[["d_lp"]], f], axis=1))
    assert np.allclose(sw["cons_d_lp"], -f["cons_d_lp"]) and np.allclose(
        sw["p241_w7"], f["p241_w7"], equal_nan=True
    )


def test_feature_sets_registered():
    assert set(F.CONSERVATION_FEATURES + F.ANCESTRAL_FEATURES + F.OTHER_FEATURES) <= set(ALL_FEATURES)
    assert model_features("asebind+oth+anc+cons")[-1] == "cons_d_lp"
