"""Build docs/ASEbind_tutorial.pdf. Every number and example row is read from the files under examples/.

Usage: python benchmarks/make_tutorial_pdf.py
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "ASEbind_tutorial.pdf"
BLUE, RED, NEUTRAL, INK, GREY = "#2a78d6", "#e34948", "#d9d8d3", "#2b2b2b", "#6b6b6b"
QS = ROOT / "examples" / "quickstart"


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["BodyText"]

    def s(name: str, **kw) -> ParagraphStyle:
        d = {"parent": base, "fontName": "Helvetica", "fontSize": 9.5, "leading": 13.5, "textColor": INK}
        d.update(kw)
        return ParagraphStyle(name, **d)

    return {
        "body": s("body", spaceAfter=5),
        "h1": s("h1", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=8, spaceAfter=6),
        "h2": s(
            "h2",
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=1,
        ),
        "small": s("small", fontSize=8, leading=10.5, textColor=GREY),
        "cell": s("cell", fontSize=8, leading=10),
        "cellb": s("cellb", fontName="Helvetica-Bold", fontSize=8, leading=10),
        "center": s("center", alignment=TA_CENTER, fontSize=10.5, leading=14),
        "code": s("code", fontName="Courier", fontSize=8.3, leading=10.8),
    }


S = styles()


def code(text: str) -> Table:
    t = Table([[Preformatted(text.strip("\n"), S["code"])]], colWidths=[17 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f3ef")),
                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(NEUTRAL)),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return t


def grid(rows: list[list[str]], widths: list[float]) -> Table:
    data = [[Paragraph(str(c), S["cellb" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK)),
                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(NEUTRAL)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def chart(pred: pd.DataFrame) -> Image:
    c = pred[pred["call"] != "none"].copy()
    c["d"] = c["p_gained"] - c["p_lost"]
    c = c.sort_values(["id", "d"])
    labels = [f"{i}  {t}" for i, t in zip(c["id"], c["tf"], strict=True)]
    fig, ax = plt.subplots(figsize=(6.6, 0.26 * len(c) + 0.9), dpi=200)
    ax.barh(range(len(c)), c["d"], color=[BLUE if v > 0 else RED for v in c["d"]], height=0.62)
    ax.set_yticks(range(len(c)), labels, fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("P(gain) - P(loss) of the effect allele", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=NEUTRAL, lw=0.5)
    ax.set_axisbelow(True)
    ax.text(
        0.98, 1.0, "gains binding", color=BLUE, fontsize=8, ha="right", va="bottom", transform=ax.transAxes
    )
    ax.text(0.02, 1.0, "loses binding", color=RED, fontsize=8, ha="left", va="bottom", transform=ax.transAxes)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    w = 15.5 * cm
    return Image(buf, width=w, height=w * fig.get_size_inches()[1] / fig.get_size_inches()[0])


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(GREY))
    canvas.drawString(2 * cm, 1.2 * cm, "ASEbind tutorial  -  github.com/AlsammanAlsamman/ASEbind")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


def main() -> None:
    v = pd.read_csv(QS / "variants_hg19.tsv", sep="\t")
    pv = pd.read_csv(QS / "expected" / "asebind_variants.tsv", sep="\t")
    p = pd.read_csv(QS / "expected" / "asebind_predictions.tsv", sep="\t")
    pe = pd.read_csv(QS / "expected_with_escores" / "asebind_predictions.tsv", sep="\t")
    ase = pd.read_csv(ROOT / "examples" / "ase_demo" / "expected" / "ase_tests.tsv", sep="\t")
    counts = pd.read_csv(ROOT / "examples" / "ase_demo" / "counts.tsv", sep="\t")
    n_tf = p["tf"].nunique()
    n_var = len(pv)
    n_ok = int((pv["genome_ref"] == pv["ref"]).sum())
    calls = p[p["call"] != "none"]
    m = p.merge(pe, on=["id", "tf"], suffixes=("", "_e"))
    same = (m["call"] == m["call_e"]).mean()
    n_pbm = pe.loc[pe["tier"] == "pbm+pwm", "tf"].nunique()
    ce = pe[pe["call"] != "none"]
    fc = pd.read_csv(ROOT / "benchmarks" / "phase3_features" / "feature_comparison.tsv", sep="	")
    auc = fc[(fc["model"] == "asebind+oth") & (fc["split"] == "by_snp")]["gain_vs_loss_auc_mean"].iloc[0]

    st = []
    st.append(
        Image(
            str(ROOT / "docs" / "assets" / "asebind_logo.png"), width=5.2 * cm, height=5.2 * cm * 1141 / 1331
        )
    )
    st.append(Spacer(1, 4))
    st.append(
        Paragraph("<b>Tutorial</b>: from a list of variants to calibrated binding changes", S["center"])
    )
    st.append(Spacer(1, 10))

    st.append(Paragraph("What ASEbind does", S["h1"]))
    st.append(
        Paragraph(
            "For each SNP and each of "
            f"{n_tf} transcription factors (TFs), ASEbind gives three calibrated probabilities: the TF "
            "<font color='#2a78d6'><b>gains</b></font> binding with the effect allele, "
            "<font color='#e34948'><b>loses</b></font> it, or nothing changes. The model was trained on "
            "allele-specific binding measured in ChIP-seq (ADASTRA), not on motif scores alone, and it is "
            "antisymmetric: swapping the two alleles swaps gain and loss exactly.",
            S["body"],
        )
    )
    st.append(
        Paragraph(
            "It answers <i>does this variant change the binding of this TF?</i> It does not predict gene "
            "expression: in genome-wide tests (README, 'What it does not do') summed binding changes did not "
            "explain allele-specific expression beyond the eQTL itself.",
            S["body"],
        )
    )

    st.append(Paragraph("1. Install", S["h2"]))
    st.append(
        code(
            """
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\\Scripts\\activate
pip install asebind
asebind doctor            # checks Python, packages, folders and external tools

# the example files used below come with the repository
git clone https://github.com/AlsammanAlsamman/ASEbind.git && cd ASEbind
"""
        )
    )
    st.append(Paragraph("Python 3.10 or newer. No GPU and no external motif scanner are needed.", S["small"]))

    st.append(Paragraph("2. Download the model and resources (once)", S["h2"]))
    st.append(
        code(
            """
asebind fetch asebind_model hocomoco_v12 jaspar2024 hg19
asebind fetch --list      # what is fetched, with md5 and sha256
"""
        )
    )
    st.append(
        grid(
            [
                ["Resource", "What it is", "Size"],
                ["asebind_model", "the trained model (GitHub release v0.1.0, md5 checked)", "4 MB"],
                [
                    "hocomoco_v12, jaspar2024",
                    "TF motifs (HOCOMOCO first, JASPAR for TFs it lacks)",
                    "< 50 MB",
                ],
                ["hg19 (or hg38)", "reference genome, unpacked and indexed", "~1 GB"],
            ],
            [4.2, 10.3, 2.5],
        )
    )
    st.append(Spacer(1, 4))
    st.append(
        Paragraph(
            "Files go to <font face='Courier'>~/.cache/asebind</font>. Set "
            "<font face='Courier'>ASEBIND_RESOURCES__DIR</font> to share one copy between users or cluster jobs.",
            S["body"],
        )
    )

    st.append(Paragraph("3. Prepare your variants", S["h2"]))
    st.append(
        Paragraph(
            "A VCF, or a tab-separated file with <font face='Courier'>chrom pos ref alt</font>, an optional "
            "<font face='Courier'>id</font>, and optionally a column naming the allele whose effect you want "
            "(e.g. the risk allele). Without it, P(gain) refers to the alt allele. The quick-start file:",
            S["body"],
        )
    )
    st.append(
        grid(
            [["id", "chrom", "pos", "ref", "alt", "effect", "note"]]
            + [
                [r["id"], r["chrom"], r["pos"], r["ref"], r["alt"], r["effect"], r["note"]]
                for _, r in v.iterrows()
            ],
            [2.3, 1.4, 2.0, 0.8, 0.8, 1.2, 8.5],
        )
    )
    st.append(Spacer(1, 4))
    st.append(
        Paragraph(
            "The configuration names the file, the genome build and the effect column "
            "(<font face='Courier'>examples/quickstart/asebind.yaml</font>):",
            S["body"],
        )
    )
    st.append(code((QS / "asebind.yaml").read_text(encoding="utf-8")))

    st.append(Paragraph("4. Run", S["h2"]))
    st.append(code("asebind --config examples/quickstart/asebind.yaml predict"))
    st.append(
        Paragraph(
            f"First the alleles are checked against the genome: here {n_ok} of {n_var} variants match. Swapped "
            "alleles and minus-strand alleles are corrected and flagged in "
            "<font face='Courier'>asebind_variants.tsv</font> (column <font face='Courier'>allele_check</font>); "
            "if fewer than 90% match, you are warned that the build may be wrong. Then every variant is scored "
            f"for every TF: {n_var} x {n_tf} = {len(p)} rows.",
            S["body"],
        )
    )
    st.append(
        grid(
            [
                ["Output file", "Content"],
                [
                    "asebind_predictions.tsv / .xlsx",
                    "one row per variant x TF (columns below); the xlsx adds a sheet of calls",
                ],
                [
                    "asebind_variants.tsv",
                    "one row per variant: alleles as given and as used, allele check, strand",
                ],
                ["asebind_run.json", "the command, resolved configuration, resources and versions"],
            ],
            [5.2, 11.8],
        )
    )

    st.append(Paragraph("5. Read the output", S["h2"]))
    st.append(
        grid(
            [
                ["Column", "Meaning"],
                [
                    "effect_allele / base_allele",
                    "P(gain) is about the effect allele compared with the base allele",
                ],
                ["p_gained, p_lost, p_none", "calibrated probabilities; they add up to 1"],
                ["call", "gained or lost when that probability is the largest and >= 0.5, else none"],
                ["tier", "pbm+pwm: motif and PBM E-scores were used; pwm: motif only"],
                ["motif_lp_base / motif_lp_effect", "best motif match, -log10 p, for each allele"],
                ["d_lp", "motif_lp_effect - motif_lp_base: the raw motif change behind the call"],
            ],
            [5.2, 11.8],
        )
    )
    st.append(Spacer(1, 6))
    top = calls.sort_values("p_none").head(8)
    st.append(
        Paragraph(f"The {len(calls)} calls among the {len(p)} rows, strongest first (first 8):", S["body"])
    )
    st.append(
        grid(
            [["id", "TF", "effect", "call", "P(gain)", "P(loss)", "P(none)", "d_lp"]]
            + [
                [
                    r["id"],
                    r["tf"],
                    r["effect_allele"],
                    r["call"],
                    f"{r['p_gained']:.2f}",
                    f"{r['p_lost']:.2f}",
                    f"{r['p_none']:.2f}",
                    f"{r['d_lp']:+.2f}",
                ]
                for _, r in top.iterrows()
            ],
            [2.4, 2.0, 1.4, 1.6, 1.6, 1.6, 1.6, 1.6],
        )
    )
    st.append(Spacer(1, 6))
    st.append(KeepTogether([chart(p), Paragraph("All calls of the quick start (no E-scores).", S["small"])]))

    st.append(Paragraph("6. What the example shows", S["h2"]))
    known = []
    for _, r in v.iterrows():
        gene, fact = r["note"].split(":", 1)
        c = calls[calls["id"] == r["id"]].sort_values("p_none")
        known.append(
            [
                f"{r['id']} ({gene.split(' (')[0]})",
                fact.strip(),
                ", ".join(f"{t} {k}" for t, k in zip(c["tf"], c["call"], strict=True)) or "no call",
            ]
        )
    st.append(grid([["Variant", "Known from the literature", "ASEbind calls"], *known], [3.6, 7.6, 5.8]))
    st.append(Spacer(1, 4))
    st.append(
        Paragraph(
            "SORT1 (C/EBP), MYC (the TCF/LEF family) and MSMB (CREB/ATF) are recovered. For TOX3, FOXA1 leans "
            "towards gain but stays under 0.5; for FTO the reported repressor ARID5B is not among the trained "
            "TFs. Read <i>no call</i> as <i>not confident</i>, not as <i>no effect</i>, and look at the "
            "probabilities of the TFs you care about.",
            S["body"],
        )
    )

    st.append(Paragraph("7. Optional: add PBM E-scores (CIS-BP)", S["h2"]))
    st.append(
        Paragraph(
            f"For {n_pbm} TFs the model can also use protein-binding-microarray 8-mer E-scores. CIS-BP "
            "distributes them through a web form (academic terms), so they are not downloaded automatically. "
            "Download <i>Escores.txt</i> from the CIS-BP bulk-download page, then:",
            S["body"],
        )
    )
    st.append(
        code(
            """
asebind fetch cisbp_escores_3.10 --register /path/to/Escores.txt
asebind model escore-cache          # one-time conversion to a fast memory-mapped table
"""
        )
    )
    st.append(
        Paragraph(
            f"On the quick start, {same:.1%} of the {len(m)} variant x TF calls are the same with and without "
            f"E-scores; with them the probabilities are sharper ({len(ce)} calls instead of {len(calls)}; "
            f"strongest P {ce[['p_gained', 'p_lost']].max().max():.2f} instead of "
            f"{calls[['p_gained', 'p_lost']].max().max():.2f}). Expected output: "
            "<font face='Courier'>examples/quickstart/expected_with_escores/</font>.",
            S["body"],
        )
    )

    st.append(Paragraph("8. Allelic-imbalance test from RNA-seq counts", S["h2"]))
    st.append(
        Paragraph(
            "<font face='Courier'>asebind ase</font> tests whether one copy of a gene (e.g. the copy carrying a "
            "risk haplotype) gives more reads than the other, with a beta-binomial model: heterozygous cases give "
            "the mean fraction, controls pin the overdispersion. Input: one row per person (x exonic SNV) with "
            "<font face='Courier'>sample, role, k, n</font> and optionally <font face='Courier'>population, "
            f"snv</font>. The demo data are simulated ({counts['sample'].nunique()} people, cases at 60%):",
            S["body"],
        )
    )
    st.append(
        code(
            """
python examples/ase_demo/make_counts.py            # writes examples/ase_demo/counts.tsv
asebind ase examples/ase_demo/counts.tsv --out results/ase_demo
"""
        )
    )
    st.append(
        grid(
            [["Group", "Cases", "Controls", "Fraction on the copy", "95% CI", "P"]]
            + [
                [
                    r["group"],
                    int(r["cases"]),
                    int(r["controls"]),
                    f"{r['p_hat']:.3f}",
                    f"{r['ci_low']:.2f}-{r['ci_high']:.2f}",
                    f"{r['p_value']:.1e}",
                ]
                for _, r in ase.iterrows()
            ],
            [2.2, 1.6, 1.8, 3.4, 2.6, 2.4],
        )
    )

    st.append(Paragraph("9. Good practice", S["h2"]))
    for t in [
        "Give the genome build explicitly (<font face='Courier'>input.build</font>) and read the build check.",
        "Check <font face='Courier'>allele_check</font> and <font face='Courier'>strand_ambiguous</font> before "
        "trusting the direction of an effect.",
        "Rank by probability; use calls as a summary. Accuracy is modest (gain vs loss AUC "
        f"{auc:.2f} on unseen SNPs), so treat a call as a hypothesis for an experiment.",
        "Binding is not expression: a lost activator site does not have to lower expression in your cell type.",
        "Every run writes <font face='Courier'>asebind_run.json</font>: keep it with the results.",
    ]:
        st.append(Paragraph(f"&bull; {t}", S["body"]))
    st.append(Spacer(1, 6))
    st.append(
        Paragraph(
            "Configuration: docs/CONFIG.md. Benchmarks: benchmarks/PHASE3_REPORT.md. Cluster scripts: "
            "scripts/hpc/. This PDF is generated by benchmarks/make_tutorial_pdf.py from the files in examples/.",
            S["small"],
        )
    )

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm,
        title="ASEbind tutorial",
        author="ASEbind",
    )
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
