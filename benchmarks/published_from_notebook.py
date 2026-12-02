"""Read SNPeBoT's published test metrics from the saved outputs of their training notebook.

Writes a small TSV so the report never types a published number by hand.
Usage: python -I benchmarks/published_from_notebook.py <CNN_training_SNPeBoT.ipynb> <out.tsv>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def cell_text(cell: dict) -> str:
    parts = []
    for o in cell.get("outputs", []):
        if "text" in o:
            parts.append("".join(o["text"]))
        else:
            parts.append("".join(o.get("data", {}).get("text/plain", [])))
    return "\n".join(parts)


def main(nb_path: str, out_path: str) -> None:
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    cells = nb["cells"]
    rows = []
    # The final metrics cell prints "TPR: .. FPR: .. Precision: .. accuracy: .. fscore: .." on the test set.
    for i, c in enumerate(cells):
        t = cell_text(c)
        if "fscore:" in t and "TPR:" in t:
            for key in ("TPR", "FPR", "Precision", "accuracy", "fscore"):
                m = re.search(rf"{key}:\s*([0-9.eE+-]+)", t)
                if m:
                    rows.append((f"test_{key.lower()}", m.group(1), f"cell {i}"))
        # model.evaluate on the test set: "... - accuracy: x - precision: .. - recall: .. - auc: x"
        if re.search(r"\d+/\d+ - \d+s - loss: [0-9.]+ - tp:", t) and "Epoch" not in t:
            for key in ("accuracy", "auc", "precision", "recall"):
                m = re.search(rf" {key}: ([0-9.]+)", t)
                if m:
                    rows.append((f"evaluate_{key}", m.group(1), f"cell {i}"))
    if not rows:
        sys.exit("no metrics found in the notebook outputs")
    lines = ["metric\tvalue\tsource"] + [f"{k}\t{v}\t{nb_path} {s}" for k, v, s in rows]
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
