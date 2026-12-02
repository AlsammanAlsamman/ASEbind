// Draws docs/assets/how_it_works.svg, the "How it works" figure of the README.
// GitHub does not run JavaScript in a README, so this script renders a static SVG; numbers are read from the
// repository's result files (training_info.json, the quick-start expected output).
// Usage: node docs/assets/make_how_it_works.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..");
const info = JSON.parse(readFileSync(join(root, "benchmarks/model_v2_oth/training_info.json"), "utf8"));
const tsv = (p) => {
  const [head, ...rows] = readFileSync(join(root, p), "utf8").trim().split(/\r?\n/);
  const cols = head.split("\t");
  return rows.map((r) => Object.fromEntries(r.split("\t").map((v, i) => [cols[i], v])));
};
const pred = tsv("examples/quickstart/expected/asebind_predictions.tsv");
const ex = pred
  .filter((r) => r.call !== "none")
  .sort((a, b) => Number(a.p_none) - Number(b.p_none))
  .find((r) => r.call === "gained");
const exVar = tsv("examples/quickstart/variants_hg19.tsv").find((r) => r.id === ex.id);
// hg19 bases either side of the example SNPs (checked against the genome FASTA); others shown as N
const FLANK = { rs12740374: ["GG", "TG"] };
const fmt = (n) => Number(n).toLocaleString("en-US");
const nTF = info.tfs.length;
const cc = info.class_counts;

const C = {
  ink: "#2b2b2b", sub: "#5f5e5a", faint: "#8a8984", line: "#d9d8d3", card: "#ffffff", bg: "#f7f6f2",
  gain: "#2a78d6", loss: "#e34948", none: "#c9c7c0", train: "#efeee9",
};
const W = 1200, H = 590;
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const text = (x, y, s, o = {}) =>
  `<text x="${x}" y="${y}" font-size="${o.size ?? 12}" font-weight="${o.weight ?? 400}" fill="${o.fill ?? C.sub}"` +
  ` text-anchor="${o.anchor ?? "start"}"${o.family ? ` font-family="${o.family}"` : ""}>${o.raw ?? esc(s)}</text>`;

// ---- prediction lane: six steps ------------------------------------------------------------------------------
const steps = [
  { title: "Your variants", lines: ["VCF or TSV", "GRCh37 or GRCh38", "optional effect allele", "(e.g. the risk allele)"] },
  { title: "Allele check", lines: ["compared with the genome", "swapped / minus-strand", "alleles fixed and flagged", "A/T, C/G flagged", "build warning < 90 %"] },
  { title: "Both alleles", lines: ["51-bp window around", "the SNP, built for", "each allele"], seq: true },
  { title: "Features", lines: ["motif scan: HOCOMOCO", "v12 and JASPAR 2024", "PBM 8-mer E-scores", "(CIS-BP, optional)", "other TFs' motifs nearby", "site strength, position"] },
  { title: "Model", lines: ["gradient boosting, run", "on both allele orders:", "swap alleles = swap", "gain and loss, exactly", "isotonic calibration"] },
  { title: "Probabilities", lines: [`for every SNP x TF`, `(${nTF} TFs)`], bars: true },
];
const cw = 170, gap = 24, x0 = (W - (steps.length * cw + (steps.length - 1) * gap)) / 2, y0 = 108, ch = 218;
let svg = "";
steps.forEach((s, i) => {
  const x = x0 + i * (cw + gap);
  const accent = i === 5 ? C.gain : C.ink;
  svg += `<g filter="url(#shadow)"><rect x="${x}" y="${y0}" width="${cw}" height="${ch}" rx="16" fill="${C.card}" stroke="${C.line}"/></g>`;
  svg += `<circle cx="${x + 26}" cy="${y0 + 28}" r="13" fill="${accent}"/>`;
  svg += text(x + 26, y0 + 32.5, String(i + 1), { size: 13, weight: 700, fill: "#fff", anchor: "middle" });
  svg += text(x + 46, y0 + 33, s.title, { size: 15, weight: 700, fill: C.ink });
  let ty = y0 + 64;
  s.lines.forEach((l) => {
    svg += text(x + 16, ty, l, { size: 12 });
    ty += 18;
  });
  if (s.seq) {
    // the two alleles of the example SNP in their sequence context
    const y = ty + 14;
    [
      [exVar.ref, C.loss, "ref"],
      [exVar.alt, C.gain, "alt"],
    ].forEach(([b, col, lab], k) => {
      const yy = y + k * 30;
      svg += text(x + 16, yy, lab, { size: 10, fill: C.faint });
      svg += text(x + 42, yy, "", {
        size: 14, family: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace", fill: C.ink,
        raw: `···${(FLANK[ex.id] ?? ["NN", "NN"])[0]}<tspan fill="${col}" font-weight="700">${b}</tspan>${(FLANK[ex.id] ?? ["NN", "NN"])[1]}···`,
      });
    });
    svg += text(x + 16, y + 56, `${ex.id} (${exVar.note.split(" (")[0]})`, { size: 10, fill: C.faint });
  }
  if (s.bars) {
    // the strongest gain call of the quick start as a stacked bar
    const bx = x + 16, by = ty + 10, bw = cw - 32, bh = 22;
    const pg = Number(ex.p_gained), pl = Number(ex.p_lost), pn = Number(ex.p_none);
    svg += `<rect x="${bx}" y="${by}" width="${bw * pg}" height="${bh}" rx="4" fill="${C.gain}"/>`;
    svg += `<rect x="${bx + bw * pg}" y="${by}" width="${bw * pl}" height="${bh}" fill="${C.loss}"/>`;
    svg += `<rect x="${bx + bw * (pg + pl)}" y="${by}" width="${bw * pn}" height="${bh}" rx="4" fill="${C.none}"/>`;
    svg += text(bx, by + 40, "", { size: 12, raw: `<tspan fill="${C.gain}" font-weight="700">gain ${pg.toFixed(2)}</tspan>` });
    svg += text(bx + bw, by + 40, "", { size: 12, anchor: "end", raw: `<tspan fill="${C.loss}" font-weight="700">loss ${pl.toFixed(2)}</tspan>` });
    svg += text(bx, by + 58, `none ${pn.toFixed(2)}`, { size: 12 });
    svg += text(bx, by + 80, `${ex.tf} at ${ex.id}`, { size: 10, fill: C.faint });
    svg += text(bx, by + 96, "call when >= 0.5", { size: 10, fill: C.faint });
  }
  if (i < steps.length - 1) {
    const ax = x + cw + 3, ay = y0 + ch / 2;
    svg += `<path d="M${ax} ${ay} L${ax + gap - 8} ${ay}" stroke="${C.ink}" stroke-width="2" marker-end="url(#arrow)"/>`;
  }
});

// ---- training lane -------------------------------------------------------------------------------------------
const ty0 = 376, th = 168;
svg += `<rect x="${x0}" y="${ty0}" width="${W - 2 * x0}" height="${th}" rx="16" fill="${C.train}" stroke="${C.line}" stroke-dasharray="5 5"/>`;
svg += text(x0 + 20, ty0 + 30, "TRAINED ONCE, SHIPPED WITH THE RELEASE", { size: 11, weight: 700, fill: C.faint });
const tot = cc.gained + cc.lost + cc.none;
const tb = [
  { t: "ADASTRA", l: ["allele-specific ChIP-seq", "measured gain, loss and", "real no-change sites"] },
  { t: `${fmt(info.trained_rows)} SNP x TF rows`, l: [`${nTF} TFs with a motif`, "and >= 20 imbalanced SNPs"], dist: true },
  { t: "Held-out testing", l: ["5 folds grouped by", "SNP, chromosome or TF", "(no leakage)"] },
];
const tw = 250, tgap = 40, tx0 = x0 + 20;
tb.forEach((b, i) => {
  const x = tx0 + i * (tw + tgap), y = ty0 + 62;
  svg += text(x, y + 4, b.t, { size: 13, weight: 700, fill: C.ink });
  b.l.forEach((l, k) => (svg += text(x, y + 24 + k * 17, l, { size: 12 })));
  if (b.dist) {
    const bw = tw - 30, by = y + 60;
    let cx = x;
    [
      [cc.gained, C.gain, "gain"],
      [cc.lost, C.loss, "loss"],
      [cc.none, C.none, "none"],
    ].forEach(([n, col]) => {
      svg += `<rect x="${cx}" y="${by}" width="${(bw * n) / tot}" height="10" fill="${col}"/>`;
      cx += (bw * n) / tot;
    });
    svg += text(x, by + 24, "", {
      size: 10,
      raw: `<tspan fill="${C.gain}">gain ${fmt(cc.gained)}</tspan>  <tspan fill="${C.loss}">loss ${fmt(cc.lost)}</tspan>  <tspan fill="${C.faint}">none ${fmt(cc.none)}</tspan>`,
    });
  }
  if (i < tb.length - 1) {
    const ax = x + tw - 6, ay = y + 20;
    svg += `<path d="M${ax} ${ay} L${ax + tgap - 6} ${ay}" stroke="${C.sub}" stroke-width="1.6" marker-end="url(#arrowSub)"/>`;
  }
});
// training -> model card: right along the lane, then up into step 5
const mx = x0 + 4 * (cw + gap) + cw / 2;
const sx = tx0 + 2 * (tw + tgap) + tw - 30, sy = ty0 + 82;
svg += `<path d="M${sx} ${sy} H${mx - 18} Q${mx} ${sy} ${mx} ${sy - 18} V${y0 + ch + 10}" fill="none" stroke="${C.gain}"` +
  ` stroke-width="2.2" stroke-dasharray="6 5" marker-end="url(#arrowBlue)"/>`;
svg += text(mx + 12, (sy + y0 + ch) / 2 + 4, "trained model", { size: 11, weight: 600, fill: C.gain });

const out = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img"
 aria-label="How ASEbind works: variants are checked against the genome, both alleles are scanned for motifs and binding features, an antisymmetric calibrated model gives P(gain), P(loss) and P(no change) for every SNP and TF; the model is trained once on ADASTRA allele-specific ChIP-seq."
 font-family="system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif">
<defs>
  <filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#000" flood-opacity="0.08"/></filter>
  <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="${C.ink}"/></marker>
  <marker id="arrowSub" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="${C.sub}"/></marker>
  <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="${C.gain}"/></marker>
</defs>
<rect width="${W}" height="${H}" rx="24" fill="${C.bg}"/>
${text(x0, 52, "How ASEbind works", { size: 24, weight: 700, fill: C.ink })}
${text(x0, 80, "From a list of variants to calibrated binding changes for every transcription factor", { size: 14 })}
${svg}
${text(W - x0, H - 22, "generated by docs/assets/make_how_it_works.mjs from the repository's result files", { size: 10, fill: C.faint, anchor: "end" })}
</svg>
`;
writeFileSync(join(here, "how_it_works.svg"), out);
console.log(`wrote ${join(here, "how_it_works.svg")} (example: ${ex.tf} at ${ex.id})`);
