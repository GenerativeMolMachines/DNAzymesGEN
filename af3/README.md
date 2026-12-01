# AlphaFold 3

Scripts that build AlphaFold 3 inputs, the cleavage-site measurements behind the manuscript counts, and the apo and holo coordinate archives. AlphaFold 3 weights are not in this repository. The 3,000 construct models behind `measurements/` were produced with a local deployment of AlphaFold 3 version 3.0.4, seed `757695114`.

```text
af3/
  scripts/         input builders and the geometry screen
  measurements/    one row per evaluated model
  structures/      empty slot for a later construct archive
  RS/              random-sequence negative models
  eds_pretrain/    Q1 DNA models, pre-trained EDS
  eds_ft/          Q1 DNA models, fine-tuned EDS
  mfe_pretrain/    Q1 DNA models, pre-trained MFE
  mfe_ft/          Q1 DNA models, fine-tuned MFE
  sequence_craft/  original outputs for the 549 SequenceCraft systems
  SC_based_generation/  Q1 DNA models, SequenceCraft-trained WGAN
```

`eds_pretrain/apo_holo.zip`, `eds_ft/apo_holo.zip`, `mfe_pretrain/apo_holo.zip`, and `mfe_ft/apo_holo.zip` sit next to `RS/`. They are ordinary Git files. Each archive holds the AlphaFold 3 models of the DNA cores listed in the matching `generated/<name>_nofilter/levenshtein_q1.csv`. The number in a filename is that table's row, counting from 1. The counts are EDS pre-training 151, EDS fine-tuning 767, MFE pre-training 69, and MFE fine-tuning 618. Every sequence has five models: `apo`, and one each with Ca, Mg, Mn, and Zn. These files contain the DNA core and, where named, that ion. They do not contain an RNA substrate. Paths inside an archive are `af3_out/<name>_nofilter_<row>_<condition>/<name>_nofilter_<row>_<condition>_model.cif`. These are the models of the sequences that passed the Levenshtein quartile. They are not the 3,000 construct models in `measurements/rez_final_3000.csv`.

`SC_based_generation/apo_holo.zip` is the same kind of archive for the WGAN trained only on SequenceCraft. It holds the 583 DNA cores in `generated/sequence_craft_nofilter/levenshtein_q1.csv`. The number in `sc_<row>_<condition>` is that table's row, counting from 1. Each sequence has five models: `apo`, and one each with Ca, Mg, Mn, and Zn. There is no RNA substrate. It is an ordinary Git file.

`sequence_craft/apo_holo.tar.bz2` is the original AlphaFold 3 output for the 549 SequenceCraft systems, in the same order as `Data/Sequence_Craft/SequenceCraft_dataset.csv` (column `e`; 349 unique sequences). Job `<i>` is row `i` of that table, counting from 0. Each job is a DNA core with five samples from seed `1880660280`. The input has no RNA and no divalent ion. Paths inside the archive are `af3_out/<i>/`. It is an ordinary Git file.

`RS/negative.zip` is an ordinary Git file. It holds the AlphaFold 3 models of the random-sequence (RS) negatives: 132 sequences, each in five conditions (`apo`, `ca`, `mg`, `mn`, `zn`), one mmCIF per condition. The paths inside the archive are `af3_out/<id>_<condition>/<id>_<condition>_model.cif`.

The geometry script reads mmCIF, so unpack an archive before passing its directory to the script.

## Scripts

Run the input builders from `af3/`. Each one reads a TSV in the current directory and writes JSON files to `af3/af3_inp/`.

```bash
cd af3
python scripts/gen_af3_inputs_apo.py    # reads apo.tsv
python scripts/gen_af3_inputs_holo.py   # reads holo.tsv
```

`apo.tsv` is `name`, `dna`, `rna`, tab-separated. `holo.tsv` adds a fourth column, a Python list of ion names such as `['Mg2+', 'Mn2+']`. One JSON is written per ion. Both builders set `modelSeeds` to `757695114`.

The geometry screen walks a file or a directory of mmCIF models:

```bash
python af3/scripts/screen_dnazyme_geometry_in_line.py af3/eds_ft/af3_out -o geometry.csv
python af3/scripts/screen_dnazyme_geometry_in_line.py af3/RS/af3_out -o rs_geometry.csv
```

It needs `gemmi` (`requirements-af3.txt`). A permissive row has O2′–P ≤ 4.0 Å and O2′–P–O5′ ≥ 140°. A strict row has O2′–P ≤ 3.6 Å and O2′–P–O5′ ≥ 150°. The script does not label a model cognate or cross.

## Measurements

`measurements/rez_final_3000.csv` has 3,000 rows, one per model of a generated construct: 60 constructs × 2 RNA pairings × 5 ionic conditions × 5 samples.

- Constructs: the ten EDS cores and ten MFE cores that passed the dot-bracket screen, each assembled with the T1S1, T1S2, and T2S1 arms. `construct` is the name used in the manuscript (`EDS39T1S1`).
- `pairing`: `cognate` is the RNA the arms were built for; `cross` is the other RNA, with the arms left unchanged.
- `condition_raw`: `apo`, `ca`, `mg`, `mn`, `zn`. Apo models have no explicitly specified divalent cation.
- `rna_name`: `EIF3C` or `WT KRAS`.
- Cleavage site is predefined: T1S1 `G15|U16`, T1S2 `G45|U46`, T2S1 `G31|U32`. On a cross model the site is a predefined GU of the RNA that is present, not the site encoded by the arms.
- `O2_P_A` is the O2′–P distance in Å. `O2_P_O5_deg` is the O2′–P–O5′ angle in degrees.
- `geometry_permissive` is 1 when `O2_P_A ≤ 4.0` and `O2_P_O5_deg ≥ 140`. `geometry_strict` is 1 when `O2_P_A ≤ 3.6` and `O2_P_O5_deg ≥ 150`. A strict model is also counted as permissive.
- `nearest_DNA_G_N1_O2_A`, `metal_P_A`, and `metal_scissile_OP_A` are the exploratory descriptors. They are not part of either geometry flag.

The manuscript counts are grouped sums of these flags. On the cognate rows, `EDS39T1S1` is permissive in 20 of 25 models, `MFE123T1S1` in 7 of 25, and `MFE191T1S2` in 3 of 25.

`measurements/rez_real_dnazymes.csv` is the 10–23 control, run with the same protocol. There are 150 models (3 oligos × 2 RNAs × 5 conditions × 5 samples) and 225 rows: each EIF3C model is scored at both GU junctions, so 75 files contribute two rows and 75 files contribute one.

`intended_site = 1` marks the 75 arm-matched evaluations. None of those rows is permissive. `family_core_sequence` is `GGCTAGCTACAACGA`.

The same distance and angle columns define `geometry_permissive` and `geometry_strict`. Interface confidence is the `iptm` and `ptm` columns of both tables. Group on the columns above. The `note` field is a comment written when the tables were assembled; it is not the cognate/cross label.
