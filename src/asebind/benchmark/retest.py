"""Run the honest re-test: every model on every split, raw and cleaned data; write TSV + xlsx results."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from asebind.benchmark import asbdata, clean, metrics, models, splits

RAW_SPLITS = ("snpebot_random", "random_row")
MIN_TF_ROWS = 50


def _summarise(folds: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in folds.columns if c not in ("data", "model", "split", "fold", "seconds")]
    g = folds.groupby(["data", "split", "model"], sort=False)
    mean = g[metric_cols].mean().add_suffix("_mean")
    sd = g[metric_cols].std(ddof=1).add_suffix("_sd")
    out = pd.concat([g.size().rename("folds"), mean, sd], axis=1).reset_index()
    return out


def _per_tf(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (data, split, model, tf), d in pred.groupby(["data", "split", "model", "tf"], sort=False):
        if len(d) < MIN_TF_ROWS:
            continue
        y = d["y"].to_numpy()
        p = d[["p_gained", "p_lost", "p_none"]].to_numpy()
        s = metrics.scores(y, p)
        rows.append({"data": data, "split": split, "model": model, "tf": tf, **s})
    return pd.DataFrame(rows)


def run(
    processed: Path,
    sequences: Path | None,
    out: Path,
    model_names: Sequence[str] = models.DEFAULT_MODELS,
    split_names: Sequence[str] = splits.SPLITS,
    seeds: Sequence[int] = (0,),
    k: int = 5,
    cnn_epochs: int = 40,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    raw = asbdata.read_processed(processed)
    if sequences is not None:
        raw = asbdata.attach_cell_lines(raw, asbdata.read_sequences(sequences))
    else:
        raw["cell_line"] = "unknown"
    cleaned, clog = clean.clean(raw)
    log(f"rows raw {len(raw)}, cleaned {len(cleaned)}")

    summary_rows = [
        {"data": name, "what": what, "value": value}
        for name, d in (("raw", raw), ("clean", cleaned))
        for what, value in [
            ("rows", len(d)),
            ("snps", d["snp"].nunique()),
            ("tfs", d["tf"].nunique()),
            ("tf_names_as_written", d["tf_raw"].nunique()),
            ("chromosomes", d["chrom"].nunique()),
            *[(f"label_{lab}", int((d["label"] == lab).sum())) for lab in asbdata.LABELS],
            *[(f"cell_line_{c}", int(n)) for c, n in d["cell_line"].value_counts().items()],
            *[
                (f"label_{lab}_cell_line_{c}", int(n))
                for (c, lab), n in d.groupby(["cell_line", "label"]).size().items()
            ],
            *[(f"top_tf_{t}", int(n)) for t, n in d["tf"].value_counts().head(10).items()],
        ]
    ]
    pd.DataFrame(summary_rows).to_csv(out / "data_summary.tsv", sep="\t", index=False)
    pd.DataFrame([{"step": k_, "rows": v} for k_, v in clog.items()]).to_csv(
        out / "cleaning_log.tsv", sep="\t", index=False
    )

    fold_rows, pred_parts, skipped = [], [], []
    for data_name, d in (("raw", raw), ("clean", cleaned)):
        wanted = [s for s in split_names if data_name == "clean" or s in RAW_SPLITS]
        swapped = asbdata.swap_alleles(d)
        for split, fold, tr, te in splits.make_splits(d, wanted, k=k, seeds=seeds):
            train, test = d.iloc[tr], d.iloc[te]
            missing = sorted(set(asbdata.LABELS) - set(train["label"]))
            if missing:
                # e.g. by_cell_line: cell lines are recorded only for "none" rows, so holding one out
                # leaves a training set without gains or losses. Such a fold cannot be scored.
                skipped.append(
                    {"data": data_name, "split": split, "fold": fold, "missing_in_train": ",".join(missing)}
                )
                log(
                    f"{data_name:5} {split:15} fold {fold:<4} skipped: no {'/'.join(missing)} rows in training"
                )
                continue
            y = models.encode(test["label"])
            for mname in model_names:
                t0 = time.time()
                m = models.build(mname, seed=fold, cnn_epochs=cnn_epochs).fit(train)
                p = m.predict_proba(test)
                ps = m.predict_proba(swapped.iloc[te])
                s = metrics.scores(y, p)
                s["flip_rate"] = metrics.flip_rate(p, ps)
                secs = round(time.time() - t0, 1)
                fold_rows.append(
                    {"data": data_name, "model": mname, "split": split, "fold": fold, **s, "seconds": secs}
                )
                log(
                    f"{data_name:5} {split:15} fold {fold:<4} {mname:24} acc {s['accuracy']:.3f} "
                    f"bal {s['balanced_accuracy']:.3f} keras_bin {s['keras_binary_accuracy']:.3f} "
                    f"flip {s['flip_rate']:.3f} ({secs}s)"
                )
                pred_parts.append(
                    pd.DataFrame(
                        {
                            "data": data_name,
                            "split": split,
                            "fold": fold,
                            "model": mname,
                            "id": test["id"].to_numpy(),
                            "tf": test["tf"].to_numpy(),
                            "y": y,
                            "p_gained": p[:, 0],
                            "p_lost": p[:, 1],
                            "p_none": p[:, 2],
                        }
                    )
                )

    pd.DataFrame(skipped, columns=["data", "split", "fold", "missing_in_train"]).to_csv(
        out / "skipped_folds.tsv", sep="\t", index=False
    )
    if not fold_rows:
        raise ValueError(f"every fold was skipped (see {out / 'skipped_folds.tsv'}); nothing to score")
    folds = pd.DataFrame(fold_rows)
    pred = pd.concat(pred_parts, ignore_index=True)
    summary = _summarise(folds)
    per_tf = _per_tf(pred)

    paths = {
        "folds": out / "results_folds.tsv",
        "summary": out / "results_summary.tsv",
        "per_tf": out / "results_per_tf.tsv",
        "predictions": out / "predictions.tsv.gz",
        "xlsx": out / "retest_results.xlsx",
        "settings": out / "retest_settings.json",
    }
    folds.to_csv(paths["folds"], sep="\t", index=False)
    summary.to_csv(paths["summary"], sep="\t", index=False)
    per_tf.to_csv(paths["per_tf"], sep="\t", index=False)
    pred.to_csv(paths["predictions"], sep="\t", index=False, float_format="%.5g")
    with pd.ExcelWriter(paths["xlsx"]) as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        folds.to_excel(xw, sheet_name="Folds", index=False)
        per_tf.to_excel(xw, sheet_name="Per TF", index=False)
        pd.DataFrame(summary_rows).to_excel(xw, sheet_name="Data", index=False)
        pd.DataFrame([{"step": k_, "rows": v} for k_, v in clog.items()]).to_excel(
            xw, sheet_name="Cleaning", index=False
        )
    paths["settings"].write_text(
        json.dumps(
            {
                "processed": str(processed),
                "sequences": str(sequences) if sequences else None,
                "models": list(model_names),
                "splits": list(split_names),
                "seeds": list(seeds),
                "k": k,
                "cnn_epochs": cnn_epochs,
                "min_tf_rows": MIN_TF_ROWS,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return paths
