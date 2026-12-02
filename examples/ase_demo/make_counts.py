"""Simulated allele-specific expression counts for the `asebind ase` demo (not real data).

40 heterozygous cases whose copy of interest carries 60 % of the reads, 40 controls at 50 %, two populations, three
exonic SNVs per person, beta-binomial overdispersion. Writes counts.tsv next to this file.
Usage: python make_counts.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
rows = []
for role, p, n_people in (("case", 0.60, 40), ("control", 0.50, 40)):
    for i in range(n_people):
        pop = "EUR" if i % 2 == 0 else "AFR"
        q = rng.beta(p * 40, (1 - p) * 40)  # person-level overdispersion around p
        for s in range(3):
            n = int(rng.integers(15, 80))
            rows.append(
                {
                    "sample": f"{role}{i + 1:02d}",
                    "role": role,
                    "population": pop,
                    "snv": f"snv{s + 1}",
                    "k": int(rng.binomial(n, q)),
                    "n": n,
                }
            )
pd.DataFrame(rows).to_csv(Path(__file__).with_name("counts.tsv"), sep="\t", index=False)
