#!/usr/bin/env python3

import json
import os

INPUT = "apo.tsv"
OUTDIR = "af3_inp"

os.makedirs(OUTDIR, exist_ok=True)

with open(INPUT) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        name, dna, rna = line.split("\t")

        apo_name = f"{name}_APO"

        data = [{
            "name": apo_name,
            "modelSeeds": [
                "757695114"
            ],
            "sequences": [
                {
                    "dnaSequence": {
                        "sequence": dna,
                        "count": 1
                    }
                },
                {
                    "rnaSequence": {
                        "sequence": rna,
                        "count": 1
                    }
                }
            ],
            "dialect": "alphafoldserver",
            "version": 1
        }]

        outfile = os.path.join(OUTDIR, f"{apo_name}.json")

        with open(outfile, "w") as out:
            json.dump(data, out, indent=2)

print("Done.")
