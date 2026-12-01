# MFE sequence generator

Copied from [DnaZymeXHSE `MFE _based_seq_generation/Server_version.ipynb`](https://github.com/GenerativeMolMachines/DnaZymeXHSE/blob/main/MFE%20_based_seq_generation/Server_version.ipynb). The folder name in that repository contains a space. The grid-search script there chooses crossover and mutation rates and does not write the sequence table, so it is not included.

`Server_version.ipynb` is the generator. It walks sequence lengths from 15 to 80, scores DNA strands with NUPACK minimum free energy, and uses one-point crossover at probability 0.75, individual mutation at 0.25, and per-site replacement at `indpb=0.2`. Nucleotides are stored as integers 1–4. Sequences with MFE below −10 are kept. The notebook writes `Sequences.csv` and then `Sequences_postproc.csv` in the working directory.

The corpus used for WGAN pre-training is the deposited table `Data/MFE/seq2 - seq2.csv`. This notebook does not overwrite it. In the saved notebook the initial population is set with `NGEN = 10000000`, and the post-processing cell uses the name `j` before it is assigned.

Install the packages in `requirements.txt` into the environment that already has NUPACK 4, then run the notebook. It expects to be executed as saved; the notes above are the limits of that saved copy.
