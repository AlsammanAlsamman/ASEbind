"""Re-test pipeline on a simulated table in the SNPeBoT processed-ASB format (known truth, CI-sized)."""

import numpy as np
import pandas as pd
import pytest

from asebind import cli as cli_mod
from asebind.benchmark import asbdata, clean, features, metrics, models, retest, splits

TFS = ["SPI1", "RUNX3", "cebpb", "CEBPB", "IRF1", "CTCF", "ELK1", "FOXA1"]


def simulate(n=900, seed=1):
    """Gain when the alt allele raises E-scores and motif match, loss when it lowers them, none otherwise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = rng.choice(["gained", "lost", "none"], p=[0.25, 0.25, 0.5])
        base = rng.normal(0.1, 0.1, 15)
        shift = {"gained": 0.25, "lost": -0.25, "none": 0.0}[label] + rng.normal(0, 0.08)
        wr, wa = base, base + shift * np.hanning(15)
        lp_ref = rng.uniform(1, 4)
        lp_alt = lp_ref + 6 * shift + rng.normal(0, 0.5)
        nr, na = wr[::2][:8], wa[::2][:8]
        chrom = f"chr{rng.integers(1, 23)}"
        snp = f"{chrom}-{1000 + i // 2}-{'ACGT'[i % 4]}-{'CGTA'[i % 4]}"
        tf = TFS[i % len(TFS)]
        rows.append(
            [
                *wr,
                *wa,
                int(abs(shift) > 0.1),
                *nr,
                *na,
                label,
                10**-lp_ref,
                10 ** -max(lp_alt, 0.0),
                f"{snp}-{tf}",
            ]
        )
    return rows


@pytest.fixture
def processed(tmp_path):
    rows = simulate()
    rows.append(rows[0])  # exact duplicate
    conflict = list(rows[1])
    conflict[47] = "gained" if rows[1][47] != "gained" else "lost"  # same SNP+TF, other label
    rows.append(conflict)
    p = tmp_path / "Processed_ASB_data.csv"
    p.write_text("\n".join(", ".join(str(v) for v in r) for r in rows) + "\n")
    return p


@pytest.fixture
def sequences(tmp_path, processed):
    df = asbdata.read_processed(processed)
    lines = []
    for i, r in df.drop_duplicates("id").iterrows():
        cell = ["gm12878", "helas3", "placeholder"][i % 3]
        lines.append(
            "\t".join(
                [
                    r.chrom,
                    str(r.pos),
                    r.ref,
                    r.alt,
                    cell,
                    r.tf_raw.lower(),
                    "0.1",
                    "0.5",
                    "True",
                    "0.4",
                    "x",
                    "A" * 51,
                    "C" * 51,
                ]
            )
        )
    p = tmp_path / "ASB_sequences.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_read_and_parse(processed):
    df = asbdata.read_processed(processed)
    assert len(df) == 902
    assert set(df["label"]) == {"gained", "lost", "none"}
    assert df["tf"].nunique() == 7  # cebpb / CEBPB merged
    assert df.loc[0, "snp"].startswith("chr")


def test_cell_lines(processed, sequences):
    df = asbdata.attach_cell_lines(asbdata.read_processed(processed), asbdata.read_sequences(sequences))
    assert set(df["cell_line"]) <= {"gm12878", "helas3", "unknown", "multiple"}
    assert (df["cell_line"] == "unknown").any()


def test_clean_removes_duplicates_and_conflicts(processed):
    df, log = clean.clean(asbdata.read_processed(processed))
    assert log["removed_duplicate_snp_tf_label"] >= 1
    assert log["removed_conflicting_snp_tf"] >= 2
    assert not df.duplicated(["snp", "tf"]).any()
    assert log["rows_out"] == len(df)


def test_swap_is_an_involution(processed):
    df = asbdata.read_processed(processed)
    back = asbdata.swap_alleles(asbdata.swap_alleles(df))
    pd.testing.assert_frame_equal(df, back)
    sw = asbdata.swap_alleles(df)
    assert (sw.loc[df["label"] == "gained", "label"] == "lost").all()
    np.testing.assert_allclose(features.delta_motif(sw)[:, 0], -features.delta_motif(df)[:, 0])


def test_cnn_grid_matches_published_layout(processed):
    df = asbdata.read_processed(processed)
    g = features.cnn_grid(df)
    assert g.shape == (len(df), 8, 4, 1)
    assert g[0, 0, 0, 0] == df.loc[0, "w_ref_1"]
    assert g[0, 7, 2, 0] == df.loc[0, "p_ref"] and g[0, 7, 3, 0] == df.loc[0, "p_alt"]


def test_grouped_splits_are_disjoint(processed, sequences):
    df = asbdata.attach_cell_lines(asbdata.read_processed(processed), asbdata.read_sequences(sequences))
    df, _ = clean.clean(df)
    seen = set()
    for name, _fold, tr, te in splits.make_splits(df, seeds=(0,)):
        seen.add(name)
        assert len(np.intersect1d(tr, te)) == 0
        col = splits.GROUP_COLUMN.get(name)
        if col:
            assert not set(df[col].iloc[tr]) & set(df[col].iloc[te])
            assert not df[col].iloc[te].isin(["unknown", "multiple"]).any()
    assert seen == set(splits.SPLITS)


def test_snpebot_random_is_balanced(processed):
    df = asbdata.read_processed(processed)
    tr, te = splits.snpebot_random(df["label"], seed=0)
    counts = df["label"].iloc[tr].value_counts()
    assert counts.nunique() == 1
    assert counts.iloc[0] == int(df["label"].value_counts().min() * 0.7)
    assert len(tr) + len(te) == len(df)


def test_antisymmetric_wrapper_is_exact(processed):
    df, _ = clean.clean(asbdata.read_processed(processed))
    m = models.build("hgb_engineered+antisym").fit(df.iloc[:500])
    test = df.iloc[500:]
    p = m.predict_proba(test)
    q = m.predict_proba(asbdata.swap_alleles(test))
    np.testing.assert_allclose(p[:, 0], q[:, 1], atol=1e-12)
    np.testing.assert_allclose(p[:, 2], q[:, 2], atol=1e-12)
    assert metrics.flip_rate(p, q) == pytest.approx(1.0, abs=0.01)  # argmax ties are the only exception


def test_metrics_reference_values():
    y = np.array([0, 1, 2, 2])
    perfect = np.eye(3)[y]
    s = metrics.scores(y, perfect)
    assert s["accuracy"] == 1 and s["keras_binary_accuracy"] == 1 and s["gain_vs_loss_auc"] == 1
    # always "none": 3-class accuracy 0.5 but Keras binary accuracy 2/3 -- why the published number looks high
    s = metrics.scores(y, np.tile([0.0, 0.0, 1.0], (4, 1)))
    assert s["accuracy"] == 0.5
    assert s["keras_binary_accuracy"] == pytest.approx(8 / 12)


def test_end_to_end(tmp_path, processed, sequences):
    paths = retest.run(
        processed,
        sequences,
        tmp_path / "out",
        model_names=["lr_delta_motif", "hgb_engineered", "hgb_engineered+antisym"],
        split_names=["snpebot_random", "by_snp", "by_tf"],
        k=3,
        log=lambda s: None,
    )
    summ = pd.read_csv(paths["summary"], sep="\t")
    assert set(summ["data"]) == {"raw", "clean"}
    assert not ((summ["data"] == "raw") & (summ["split"] == "by_tf")).any()
    clean_snp = summ[(summ["data"] == "clean") & (summ["split"] == "by_snp")]
    assert (clean_snp["accuracy_mean"] > 0.6).all()  # simulated signal is learnable
    assert paths["xlsx"].exists()
    pred = pd.read_csv(paths["predictions"], sep="\t")
    assert {"p_gained", "p_lost", "p_none"} <= set(pred.columns)


def test_fold_without_a_class_is_skipped(tmp_path, processed, sequences):
    """As in SNPeBoT's data: cell lines are recorded only for "none" rows, so a held-out cell line can leave
    the training set without gains or losses. Such folds are logged in skipped_folds.tsv, not fitted."""
    df = asbdata.read_processed(processed)
    key = ["chrom", "pos", "ref", "alt", "tf"]
    not_none = {tuple(map(str, k)) for k in df.loc[df["label"] != "none", key].itertuples(index=False)}
    out = []
    for line in sequences.read_text().splitlines():
        f = line.split("\t")
        if (f[0], f[1], f[2], f[3], asbdata.normalise_tf(f[5])) in not_none:
            f[4] = "placeholder"
        out.append("\t".join(f))
    seq2 = tmp_path / "seq_none_only.tsv"
    seq2.write_text("\n".join(out) + "\n")
    paths = retest.run(
        processed,
        seq2,
        tmp_path / "out2",
        model_names=["lr_delta_motif"],
        split_names=["by_snp", "by_cell_line"],
        k=3,
        log=lambda s: None,
    )
    skipped = pd.read_csv(tmp_path / "out2" / "skipped_folds.tsv", sep="\t")
    assert len(skipped) > 0
    assert set(skipped["split"]) == {"by_cell_line"}
    assert paths["summary"].exists()


def test_cli_constants_match_modules():
    assert tuple(cli_mod.DEFAULT_MODELS) == tuple(models.DEFAULT_MODELS)
    assert tuple(cli_mod.SPLITS) == tuple(splits.SPLITS)


def test_unknown_names():
    with pytest.raises(ValueError):
        models.build("nope")
    with pytest.raises(ValueError):
        list(splits.make_splits(pd.DataFrame({"label": ["none"]}), ["nope"]))
