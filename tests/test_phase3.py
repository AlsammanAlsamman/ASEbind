"""Phase 2b/3 code on simulated data with known truth (tests/sim/simulate.py)."""

import itertools
import zipfile

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from asebind.cli import cli
from asebind.io.variants import build_check, check_alleles, read_variants
from asebind.model import adastra
from asebind.model import features as F
from asebind.model.classifier import SWAP_CLASSES, BindingModel, encode
from asebind.model.train import evaluate, train_final
from asebind.motifs.pwm import Motif, one_hot, read_meme, scan_snp
from asebind.resources import fetch as R
from asebind.resources.genome import Fasta, build_fai
from tests.sim import simulate as S


@pytest.fixture
def meme(tmp_path):
    return S.meme_file(tmp_path / "sim_meme.txt")


@pytest.fixture
def motifs(meme):
    return {m.tf: [m] for m in read_meme(meme, "jaspar2024")}


def test_meme_reader(motifs):
    assert set(motifs) == {"TFA", "TFB"}
    assert motifs["TFA"][0].length == 8
    assert np.allclose(motifs["TFA"][0].probs.sum(1), 1)


def test_pvalue_is_exact():
    rng = np.random.default_rng(3)
    m = Motif("m", "M", "test", rng.dirichlet(np.ones(4) * 0.5, size=4))
    scores = np.array(
        [
            sum(m.logodds[j, "ACGT".index(b)] for j, b in enumerate(s))
            for s in itertools.product("ACGT", repeat=4)
        ]
    )
    for s in np.quantile(scores, [0.1, 0.5, 0.9, 0.99, 1.0]):
        brute = (np.round(scores * 100) >= np.round(s * 100)).mean()
        assert m.pvalue(np.array([s]))[0] == pytest.approx(brute, rel=0.02, abs=1e-12)


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("offset", [0, 3, 7])
def test_scan_finds_planted_site(motifs, strand, offset):
    m = motifs["TFA"][0]
    site = S.MOTIFS["TFA"] if strand == "+" else S.revcomp(S.MOTIFS["TFA"])
    rng = np.random.default_rng(offset)
    seq = list(S.random_seq(rng, 61))
    start = 30 - offset
    seq[start : start + 8] = list(site)
    r = scan_snp(m, one_hot(["".join(seq)]), 30)
    assert r["strand"][0] == (1 if strand == "+" else -1)
    assert -np.log10(m.pvalue(r["score"]))[0] > 4
    expected = offset if strand == "+" else 7 - offset
    assert r["snp_index"][0] == expected


def test_site_away_from_snp_is_ignored(motifs):
    m = motifs["TFA"][0]
    rng = np.random.default_rng(1)
    seq = list(S.random_seq(rng, 61))
    seq[2:10] = list(S.MOTIFS["TFA"])  # far from the centre (30)
    r = scan_snp(m, one_hot(["".join(seq)]), 30)
    assert -np.log10(m.pvalue(r["score"]))[0] < 4


def test_fasta(tmp_path):
    path, _ = S.genome_with_sites(tmp_path / "g.fa", n_sites=20, line=50)
    seq = "".join(line.strip() for line in path.read_text().splitlines()[1:])
    fai = build_fai(path)
    assert fai.read_text().split("\t")[:2] == ["chrS", str(len(seq))]
    with Fasta(path) as g:
        assert g.fetch("chrS", 0, 10) == seq[:10]
        assert g.fetch("S", 95, 160) == seq[95:160]
        assert g.base("chrS", 31) == seq[30]
        assert g.fetch("chrS", len(seq) - 5, len(seq) + 10) == seq[-5:]


def test_allele_checks(tmp_path):
    path, truth = S.genome_with_sites(tmp_path / "g.fa", n_sites=10)
    t = truth.iloc[:6].copy()
    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    rows = [
        (t.ref[0], t.alt[0]),  # ok
        (t.alt[1], t.ref[1]),  # swapped
        (comp[t.ref[2]], comp[t.alt[2]]),  # minus strand
        ("N", "N"),  # dropped by the reader (not ACGT)
    ]
    tsv = tmp_path / "v.tsv"
    lines = ["chrom\tpos\tref\talt\tid\trisk"]
    for i, (r, a) in enumerate(rows):
        lines.append(f"chrS\t{t.pos[i]}\t{r}\t{a}\tv{i}\t{a}")
    tsv.write_text("\n".join(lines) + "\n")
    v = read_variants(tsv, "risk")
    assert len(v) == 3
    with Fasta(path) as g:
        c = check_alleles(v, g)
    expect_strand = "strand_ambiguous" if comp[t.ref[2]] == t.alt[2] else None
    assert c["allele_check"].tolist()[:2] == ["ok", "alleles_swapped"]
    if expect_strand is None:
        assert c["allele_check"][2] in ("strand_flipped", "strand_flipped_and_swapped")
    assert (c["ref"] == c["genome_ref"]).iloc[:2].all()
    assert c["direction"][0] == "risk_vs_other"  # risk = alt
    assert c["direction"][1] == "risk_is_ref"  # risk given as the 'alt' of a swapped pair = genome ref
    assert build_check(c)["build_ok"]


def _features(tmp_path, n=600):
    path, truth = S.genome_with_sites(tmp_path / "g.fa", n_sites=n)
    motifs = {m.tf: [m] for m in read_meme(S.meme_file(tmp_path / "m_meme.txt"), "jaspar2024")}
    ctx = F.Context(motifs=motifs)
    with Fasta(path) as g:
        seqs, match = F.flanks(g, truth)
    assert match.all()
    return truth, seqs, ctx, F.build(truth, seqs, ctx)


def test_features_swap_exact(tmp_path):
    truth, seqs, ctx, X = _features(tmp_path, n=60)
    flipped = truth.assign(ref=truth["alt"], alt=truth["ref"])
    Xf = F.build(flipped, seqs, ctx)
    pd.testing.assert_frame_equal(
        F.swap(X).reset_index(drop=True), Xf.reset_index(drop=True), check_exact=False
    )


def test_features_follow_truth(tmp_path):
    truth, _, _, X = _features(tmp_path, n=300)
    d = X["d_lp"].to_numpy()
    lab = truth["label"].to_numpy()
    assert np.median(d[lab == "gained"]) > 1 > -1 > np.median(d[lab == "lost"])
    assert np.median(X["lp_best"][lab == "none"]) < np.median(X["lp_best"][lab != "none"])


def test_model_antisymmetric_and_calibrated(tmp_path):
    truth, _, _, X = _features(tmp_path, n=600)
    y = encode(truth["label"])
    m = BindingModel(seed=0, params={**BindingModel().params, "max_iter": 50}).fit(X, y)
    raw = m.predict_raw(X)
    m.calibrator.fit(raw, y)
    p, ps = m.predict_proba(X), m.predict_proba(F.swap(X))
    assert np.allclose(p, ps[:, SWAP_CLASSES], atol=1e-12)
    assert np.allclose(p.sum(1), 1)
    assert (p.argmax(1) == y).mean() > 0.8


def test_evaluate_and_train(tmp_path):
    truth, _, _, X = _features(tmp_path, n=600)
    data = pd.concat([truth, X], axis=1)
    data["chrom"] = np.where(
        np.arange(len(data)) % 3 == 0, "chr1", np.where(np.arange(len(data)) % 3 == 1, "chr2", "chr3")
    )
    paths = evaluate(
        data, tmp_path / "ev", ["pwm_delta_lr", "asebind"], ["by_snp", "by_chrom"], k=3, log=lambda s: None
    )
    summ = pd.read_csv(paths["summary"], sep="\t")
    ase = summ[(summ["model"] == "asebind")]
    assert (ase["flip_rate_mean"] > 0.99).all()  # exact P(gain)=P(loss) ties keep their argmax
    assert (ase["antisym_max_err_mean"] < 1e-9).all()
    assert (ase["balanced_accuracy_mean"] > 0.75).all()
    p = train_final(data, tmp_path / "model" / "model.joblib")
    assert BindingModel.load(p).info["trained_rows"] == len(data)


def test_evaluate_array_units_and_merge(tmp_path):
    from asebind.model.train import eval_units

    truth, _, _, X = _features(tmp_path, n=300)
    data = pd.concat([truth, X], axis=1)
    data["chrom"] = np.where(np.arange(len(data)) % 2 == 0, "chr1", "chr2")
    args = (["pwm_delta_lr"], ["by_snp", "by_chrom"])
    n = len(eval_units(data, *args, k=2))
    assert n == 4
    with pytest.raises(FileNotFoundError):
        evaluate(data, tmp_path / "ev", *args, k=2, log=lambda s: None, merge_only=True)
    for t in range(n):  # as array tasks: no merge yet
        assert evaluate(data, tmp_path / "ev", *args, k=2, log=lambda s: None, task=t) == {}
    seen = []
    paths = evaluate(data, tmp_path / "ev", *args, k=2, log=seen.append)  # nothing rerun, then merged
    assert len(seen) == n and all("done earlier" in s for s in seen)
    assert len(pd.read_csv(paths["folds"], sep="\t")) == n
    assert len(pd.read_csv(paths["predictions"], sep="\t")) == 2 * len(data)


def test_adastra_labels(tmp_path):
    tfdir = tmp_path / "TF"
    tfdir.mkdir()
    src = S.adastra_tf_file(tfdir / "TFA_HUMAN.tsv", n=400)
    S.adastra_tf_file(tfdir / "NOMOTIF_HUMAN.tsv", n=50)
    lab, counts = adastra.build_labels(
        tfdir, {"TFA"}, min_asb=5, none_per_asb=0.5, min_none=10, log=lambda s: None
    )
    assert set(lab["tf"]) == {"TFA"}
    n_alt = int(((src["fdrp_bh_alt"] < 0.05) & (src["fdrp_bh_ref"] >= 0.05)).sum())
    assert (lab["label"] == "gained").sum() == n_alt
    assert (lab["label"] == "none").sum() == max(10, int(0.5 * (lab["label"] != "none").sum()))
    assert (lab.loc[lab["label"] == "none", "total_cover"] >= 40).all()
    assert counts.set_index("tf").loc["NOMOTIF", "used"] == False  # noqa: E712
    first = lab.iloc[0]
    assert first["pos"] == src.set_index("ID").loc[first["rsid"], "end"]  # 1-based position = bed end


def test_safe_unzip_rejects_traversal(tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(R.FetchError):
        R.safe_unzip(z, tmp_path / "out")
    assert R._filename("https://zenodo.org/api/records/1/files/A.zip/content") == "A.zip"


def test_fetch_local_with_md5(tmp_path, monkeypatch):
    from asebind.resources import registry

    src = tmp_path / "src.txt"
    src.write_text("hello\n")
    md5, _ = R.file_hashes(src)
    res = registry.Resource("toy", "toy", "1", "none", (registry.FileSpec(src.as_uri(), md5=md5),))
    monkeypatch.setitem(registry.RESOURCES, "toy", res)
    monkeypatch.setattr(R, "RESOURCES", registry.RESOURCES)
    R.fetch("toy", tmp_path / "res", log=lambda s: None)
    man = R.manifest("toy", tmp_path / "res")
    assert man["files"][0]["md5"] == md5 and len(man["files"][0]["sha256"]) == 64
    bad = registry.Resource("toy2", "toy", "1", "none", (registry.FileSpec(src.as_uri(), md5="0" * 32),))
    monkeypatch.setitem(registry.RESOURCES, "toy2", bad)
    with pytest.raises(R.FetchError):
        R.fetch("toy2", tmp_path / "res", log=lambda s: None)


@pytest.mark.parametrize("model_type", ["asebind", "asebind+oth"])
def test_predict_end_to_end(tmp_path, model_type):
    truth, seqs, ctx, X = _features(tmp_path, n=600)
    data = pd.concat([truth, X], axis=1)
    if model_type == "asebind+oth":
        from asebind.model import other_motifs

        data = pd.concat([data, other_motifs.build(truth, seqs, ctx.motifs)], axis=1)
    root = tmp_path / "res"
    R.register("jaspar2024", tmp_path / "m_meme.txt", root, log=lambda s: None)
    R.register("hg38", tmp_path / "g.fa", root, log=lambda s: None)
    model = train_final(data, root / "models" / "asebind-v1" / "model.joblib", model=model_type)
    vcf = tmp_path / "v.vcf"
    t = truth.iloc[:8]
    vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n"
        + "".join(f"chrS\t{r.pos}\tv{i}\t{r.ref}\t{r.alt}\n" for i, r in enumerate(t.itertuples()))
    )
    out = tmp_path / "pred"
    res = CliRunner().invoke(
        cli,
        [
            "--set",
            f"resources.dir={root}",
            "--set",
            "input.build=GRCh38",
            "--set",
            f"model.path={model}",
            "predict",
            str(vcf),
            "--out",
            str(out),
            "--workers",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    pred = pd.read_csv(out / "asebind_predictions.tsv", sep="\t")
    assert set(pred["tf"]) == {"TFA", "TFB"} and len(pred) == 16
    assert (out / "asebind_predictions.xlsx").exists() and (out / "asebind_run.json").exists()
    own = pred.merge(t.assign(id=[f"v{i}" for i in range(len(t))])[["id", "tf", "label"]], on=["id", "tf"])
    called = own[own["label"] != "none"]
    assert (called["call"] == called["label"]).mean() >= 0.5


def test_escore_cache_and_features(tmp_path):
    from itertools import product

    from asebind.motifs.escore import EscoreTable, build_cache, column_tf, escore_features, revcomp

    canon = sorted({min(k, revcomp(k)) for k in ("".join(p) for p in product("ACGT", repeat=8))})
    rng = np.random.default_rng(0)
    cols = [
        "M1_3.10:Weirauch13:TFA_1_ArrayA",
        "M2_3.10:Barrera2016:TFA_R10Q_R1",
        "M3_3.10:Barrera2016:TFB_REF_R1",
    ]
    vals = rng.uniform(-0.5, 0.2, size=(len(canon), 3))
    site = "TGATTCAC"
    for k in (site[i:] + "A" * i for i in range(1)):  # the exact site 8-mer scores high
        vals[canon.index(min(k, revcomp(k))), 0] = 0.49
    lines = ["8mer\t" + "\t".join(cols)]
    lines += [k + "\t" + "\t".join(f"{v:.4f}" for v in row) for k, row in zip(canon, vals, strict=True)]
    lines += ["\t" + "\t".join("0.1" for _ in cols)] * 5  # unlabelled rows, as in some exports
    t = tmp_path / "Escores.txt"
    t.write_text("\n".join(lines) + "\n")
    assert column_tf(cols[1]) == "" and column_tf(cols[2]) == "TFB"
    tab = EscoreTable(build_cache(t, tmp_path / "cache"))
    assert tab.mat.shape == (len(canon), 3)
    assert tab.tfs() == {"TFA", "TFB"} and tab.tf_matrix("TFA").shape[1] == 1
    ref = "C" * 26 + "TGATTCAC" + "C" * 27  # site starts at 26, centre 30 inside it
    alt = ref[:30] + "G" + ref[31:]
    f = escore_features(tab, "TFA", [ref], [alt], 30)
    assert f["e_max_ref"][0] == pytest.approx(0.49, abs=1e-3) and f["e_max_alt"][0] < 0.49


def test_other_motifs_scan_matches_scan_snp(tmp_path):
    from asebind.model.other_motifs import Scanner

    motifs = {m.tf: [m] for m in read_meme(S.meme_file(tmp_path / "m_meme.txt"), "jaspar2024")}
    rng = np.random.default_rng(1)
    seqs = ["".join(rng.choice(list("ACGT"), 61)) for _ in range(200)]
    seqs[0] = "N" * 25 + seqs[0][25:]  # unknown bases scored as the column minimum
    seqs[1] = seqs[1][:40] + "N" * 21
    sc = Scanner(motifs)
    got = sc.best_lp(seqs, centre=30)
    oh = one_hot(seqs)
    for j, tf in enumerate(sc.tfs):
        m = motifs[tf][0]
        want = -np.log10(m.pvalue(scan_snp(m, oh, 30)["score"]))
        assert np.allclose(got[:, j], want)


def test_other_motifs_features(tmp_path):
    from asebind.model import other_motifs
    from asebind.model.features import OTHER_FEATURES

    truth, seqs, ctx, _ = _features(tmp_path, n=120)
    oth = other_motifs.build(truth, seqs, ctx.motifs)
    assert list(oth.columns) == OTHER_FEATURES
    # the row's own TF is left out: with two TFs, "other" is exactly the other TF's own-motif features
    other_tf = truth["tf"].map({"TFA": "TFB", "TFB": "TFA"})
    X_other = F.build(truth.assign(tf=other_tf), seqs, ctx)
    assert np.allclose(oth["oth_lp_best"], X_other["lp_best"])
    site = X_other["lp_best"] >= F.SITE_LP
    assert np.allclose(oth["oth_d_sum"], np.where(site, X_other["d_lp"], 0), atol=1e-6)
    # exact under an allele swap
    flipped = truth.assign(ref=truth["alt"], alt=truth["ref"])
    oth_f = other_motifs.build(flipped, seqs, ctx.motifs)
    both = pd.concat([truth[[]], oth], axis=1)
    pd.testing.assert_frame_equal(
        F.swap(both).reset_index(drop=True), oth_f.reset_index(drop=True), check_exact=False
    )


def test_feature_set_model(tmp_path):
    from asebind.model import other_motifs
    from asebind.model.train import model_features

    truth, seqs, ctx, X = _features(tmp_path, n=300)
    data = pd.concat([truth, X, other_motifs.build(truth, seqs, ctx.motifs)], axis=1)
    data["chrom"] = np.where(np.arange(len(data)) % 2 == 0, "chr1", "chr2")
    assert model_features("asebind+oth")[-1] == "oth_d_sum"
    with pytest.raises(ValueError):
        model_features("asebind+nope")
    paths = evaluate(data, tmp_path / "ev", ["asebind", "asebind+oth"], ["by_snp"], k=2, log=lambda s: None)
    s = pd.read_csv(paths["summary"], sep="\t").set_index("model")
    assert s.loc["asebind+oth", "antisym_max_err_mean"] < 1e-9


def test_predict_refuses_unsupported_feature_sets():
    from types import SimpleNamespace

    from asebind.predict import add_model_features

    model = SimpleNamespace(features=[*F.FEATURES, "anc_dir"])
    with pytest.raises(ValueError, match="anc_dir"):
        add_model_features(model, pd.DataFrame(), pd.DataFrame(), [], None)
