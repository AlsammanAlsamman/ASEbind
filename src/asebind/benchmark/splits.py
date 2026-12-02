"""Train/test splits (I-10).

``snpebot_random`` reproduces the published protocol: per class, a random 70 % of the smallest class goes to
training (balanced), every other row is test. The grouped splits keep a SNP, a TF, a chromosome or a cell line
entirely on one side.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

Split = tuple[str, int, np.ndarray, np.ndarray]  # (split name, fold, train idx, test idx)

GROUP_COLUMN = {"by_snp": "snp", "by_tf": "tf", "by_chrom": "chrom", "by_cell_line": "cell_line"}
SPLITS = ("snpebot_random", "random_row", *GROUP_COLUMN)


def snpebot_random(labels: pd.Series, seed: int, frac: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lab = labels.to_numpy()
    n_train = int(min(np.sum(lab == c) for c in np.unique(lab)) * frac)
    train = np.concatenate(
        [rng.choice(np.flatnonzero(lab == c), n_train, replace=False) for c in np.unique(lab)]
    )
    test = np.setdiff1d(np.arange(len(lab)), train)
    return np.sort(train), test


def _shuffled_groups(groups: pd.Series, seed: int) -> np.ndarray:
    """GroupKFold is deterministic; relabel groups at random so the seed decides the folds."""
    uniq = groups.unique()
    perm = dict(zip(uniq, np.random.default_rng(seed).permutation(len(uniq)), strict=True))
    return groups.map(perm).to_numpy()


def make_splits(df: pd.DataFrame, names=SPLITS, k: int = 5, seeds=(0,)) -> Iterator[Split]:
    for name in names:
        for seed in seeds:
            if name == "snpebot_random":
                tr, te = snpebot_random(df["label"], seed)
                yield name, seed, tr, te
            elif name == "random_row":
                skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
                for f, (tr, te) in enumerate(skf.split(np.zeros(len(df)), df["label"])):
                    yield name, seed * 100 + f, tr, te
            elif name in GROUP_COLUMN:
                col = GROUP_COLUMN[name]
                usable = np.flatnonzero(~df[col].isin(["unknown", "multiple"]).to_numpy())
                groups = df[col].iloc[usable]
                n_groups = groups.nunique()
                if n_groups < 2:
                    continue
                gkf = GroupKFold(n_splits=min(k, n_groups))
                for f, (tr, te) in enumerate(gkf.split(usable, groups=_shuffled_groups(groups, seed))):
                    yield name, seed * 100 + f, usable[tr], usable[te]
            else:
                raise ValueError(f"unknown split {name!r}; choose from {SPLITS}")
