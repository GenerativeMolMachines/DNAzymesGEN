# EDS sequence generator

Copied from [DnaZymeXHSE `Distribusion_based_seq_generation/algorithm.py`](https://github.com/GenerativeMolMachines/DnaZymeXHSE/blob/main/Distribusion_based_seq_generation/algorithm.py).

`algorithm.py` builds a synthetic DNA corpus with DEAP. Fitness is the sum of one-dimensional Wasserstein distances on GC-content, Shannon entropy, and mean Levenshtein distance, with the Levenshtein term weighted by 2. The run uses 30 generations, tournament selection, two-point crossover, and `mutShuffleIndexes` (`indpb=0.2`). It writes `result.csv` in the working directory.

The input path now points at `Data/Sequence_Craft/SequenceCraft_dataset.csv`. That table stores the oligo in column `e`; the script renames it to `sequence`. Rows 57, 123, and 127 are dropped, as in the original script.

The corpus used for WGAN pre-training is the deposited table `Data/EDS/distrib_result.csv`. This script does not overwrite it. In the copied source each individual contains `N = 600000` sequences and the population size is 100, so a run does not by itself reproduce the deposited table.

```bash
pip install -r scripts/generation/eds/requirements.txt
python scripts/generation/eds/algorithm.py
```
