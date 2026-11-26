# AlphaFold 3 measurements

Row-level cleavage-site measurements for the DNAzyme–RNA models. The geometry counts in the manuscript are computed from these two tables. AlphaFold 3 weights are not in this repository; the models were produced with a local deployment of AlphaFold 3 version 3.0.4, seed `757695114`.

Coordinates (mmCIF) and per-residue confidence (pLDDT) are not included. Interface confidence is the `iptm` and `ptm` columns.

Group on the columns below. The `note` field is a comment written when the tables were assembled; it is not the cognate/cross label.

## `rez_final_3000.csv`

3,000 rows, one per model of a generated construct. The grid is 60 constructs × 2 RNA pairings × 5 ionic conditions × 5 samples.

- Constructs: the ten EDS cores and ten MFE cores that passed the dot-bracket screen, each assembled with the T1S1, T1S2, and T2S1 arms. `construct` is the name used in the manuscript (`EDS39T1S1`).
- `pairing`: `cognate` is the RNA the arms were built for; `cross` is the other RNA, with the arms left unchanged.
- `condition_raw`: `apo`, `ca`, `mg`, `mn`, `zn`. Apo models have no explicitly specified divalent cation.
- `rna_name`: `EIF3C` or `WT KRAS`.
- Cleavage site is predefined: T1S1 `G15|U16`, T1S2 `G45|U46`, T2S1 `G31|U32`. On a cross model the site is a predefined GU of the RNA that is present, not the site encoded by the arms.
- `O2_P_A` is the O2′–P distance in Å. `O2_P_O5_deg` is the O2′–P–O5′ angle in degrees.
- `geometry_permissive` is 1 when `O2_P_A ≤ 4.0` and `O2_P_O5_deg ≥ 140`. `geometry_strict` is 1 when `O2_P_A ≤ 3.6` and `O2_P_O5_deg ≥ 150`. A strict model is also counted as permissive.
- `nearest_DNA_G_N1_O2_A`, `metal_P_A`, and `metal_scissile_OP_A` are the exploratory descriptors. They are not part of either geometry flag.

The manuscript counts are grouped sums of these flags. On the cognate rows, `EDS39T1S1` is permissive in 20 of 25 models, `MFE123T1S1` in 7 of 25, and `MFE191T1S2` in 3 of 25.

## `rez_real_dnazymes.csv`

The 10–23 control, run with the same protocol. There are 150 models (3 oligos × 2 RNAs × 5 conditions × 5 samples) and 225 rows: each EIF3C model is scored at both GU junctions, so 75 files contribute two rows and 75 files contribute one.

`intended_site = 1` marks the 75 arm-matched evaluations. None of those rows is permissive. `family_core_sequence` is `GGCTAGCTACAACGA`.

The same distance and angle columns define `geometry_permissive` and `geometry_strict`.

## Not in this folder

`rez_apo.csv`, `rez_holo.csv`, `rez_target2.csv`, and the separate ipTM tables are intermediate extracts. Their labels do not match this release (one of them still calls the second RNA a G12V KRAS). Do not use them to recompute the manuscript tables.
