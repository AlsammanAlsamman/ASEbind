"""Label cleaning (I-9): one spelling per TF, no duplicate rows, no rows whose identical features carry
different labels."""

from __future__ import annotations

import pandas as pd

from asebind.benchmark.asbdata import feature_matrix


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the cleaned table and a log of how many rows each step removed."""
    log: dict[str, int] = {"rows_in": len(df)}
    log["tf_names_raw"] = df["tf_raw"].nunique()
    log["tf_names_normalised"] = df["tf"].nunique()

    # 1. Same SNP, same TF (after normalising), same label: one row.
    d = df.drop_duplicates(["snp", "tf", "label"])
    log["removed_duplicate_snp_tf_label"] = len(df) - len(d)

    # 2. Same SNP and TF with different labels: conflicting, drop all.
    n_labels = d.groupby(["snp", "tf"])["label"].transform("nunique")
    conflicting = n_labels > 1
    log["removed_conflicting_snp_tf"] = int(conflicting.sum())
    d = d[~conflicting]

    # 3. Identical feature vectors with different labels (any SNP/TF): the features cannot tell them apart.
    fkey = pd.Series([hash(r.tobytes()) for r in feature_matrix(d)], index=d.index)
    labels_per_vec = d.groupby(fkey)["label"].transform("nunique")
    conflicting_vec = labels_per_vec > 1
    log["removed_conflicting_identical_features"] = int(conflicting_vec.sum())
    d = d[~conflicting_vec]

    log["identical_feature_rows_kept"] = int(fkey[d.index].duplicated(keep=False).sum())
    log["rows_out"] = len(d)
    log["snps_out"] = d["snp"].nunique()
    log["tfs_out"] = d["tf"].nunique()
    return d.reset_index(drop=True), log
