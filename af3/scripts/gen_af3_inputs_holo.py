#!/usr/bin/env python3

import ast
import json
import os
import re

INPUT = "holo.tsv"
OUTDIR = "af3_inp"

os.makedirs(OUTDIR, exist_ok=True)

with open(INPUT) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        name, dna, rna, ions_str = line.split("\t")

        ions = ast.literal_eval(ions_str)

        for ion in ions:
            # Zn2+ -> ZN, Mg2+ -> MG, Mn2+ -> MN
            ion_name = re.sub(r"[^A-Za-z]", "", ion).upper()

            data = [{
                "name": f"{name}_{ion_name}",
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
                    },
                    {
                        "ion": {
                            "ion": ion_name,
                            "count": 1
                        }
                    }
                ],
                "dialect": "alphafoldserver",
                "version": 1
            }]

            outfile = os.path.join(OUTDIR, f"{name}_{ion_name}.json")

            with open(outfile, "w") as out:
                json.dump(data, out, indent=2)

print("Done.")
