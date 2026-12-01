# DNAzymesGEN

Computational pipeline for DNAzyme discovery using generative models, structural priors, and machine-learning screening.

Despite their broad therapeutic and biotechnological potential, deoxyribozymes remain challenging to design rationally due to few consensus sequences, context-dependent activity, target inaccessibility, and a lack of large curated datasets for machine learning. This repository provides a multi-stage pipeline that combines:

- **Synthetic pre-training** on MFE-bounded or EDS-matched sequence distributions
- **Fine-tuning** on experimentally validated DNAzymes (Sequence Craft)
- **Large-scale sequence generation** from trained WGAN-GP checkpoints
- **Hierarchical screening** with an activity classifier and structural filters

Repository: [GenerativeMolMachines/DNAzymesGEN](https://github.com/GenerativeMolMachines/DNAzymesGEN)

**Publication.** This work was **accepted** to an ICML 2026 workshop in Seoul:

> *In silico evaluation of pre-training strategies based on synthetic data for functional DNA generation*  
> Ivan Golovkin, Stepan Druzhininskii, Daniil Litunovskiy, Amir Taldaev, Brilenkov Evgeny, Nikita Serov

A manuscript based on this repository is being submitted to *Digital Discovery*.

---

## Repository layout

| Directory | Description |
|-----------|-------------|
| `Data/` | Training datasets: EDS, MFE, Sequence Craft, and negative controls |
| `scripts/` | Pipeline entry points: training, generation, evaluation, MFE analysis |
| `scripts/env/` | GPU environment setup (`gpu_env.sh`) |
| `scripts/training/` | Training orchestrator and fine-tuning launcher |
| `scripts/generation/` | WGAN generation scripts, plus the EDS and MFE corpus generators |
| `scripts/evaluation/` | Checkpoint JSD evaluation |
| `scripts/analysis/` | Post-hoc MFE statistics and bootstrap tests |
| `improved_wgan_training/` | DNA sequence WGAN-GP core modules (train, generate, evaluate) |
| `FT/` | Fine-tuning helpers and MFE utilities used during generation |
| `checkpoints/` | Pre-trained and fine-tuned model checkpoints |
| `generated/` | Generated sequence pools, screening outputs, and analysis artifacts |
| `screening_pipeline/` | Classifier-based screening and secondary-structure filtering |
| `statistics/` | Dataset statistics scripts |
| `visualization/` | Embedding and UMAP visualization utilities |
| `af3/` | AlphaFold 3 input scripts, cleavage-site measurements, Q1 apo and holo models for the four generators, the original SequenceCraft outputs (`sequence_craft/`), the SequenceCraft-trained WGAN models (`SC_based_generation/`), and `RS/negative.zip` for the random-sequence negatives |

See [`generated/WORKFLOW.md`](generated/WORKFLOW.md) for checkpoint selection rationale and the full training/generation timeline.

---

## Prerequisites

- Linux with NVIDIA GPU (CUDA 11.8 recommended)
- [Git LFS](https://git-lfs.com/) — required for the WGAN checkpoints and for zip archives. Training tables, generated sequence tables, and the LightGBM model are ordinary Git files
- [Conda](https://docs.conda.io/) (Miniconda or Mambaforge)
- [NUPACK 4](https://www.nupack.org/) — **not included** in this repo; install separately for MFE calculations and screening

### Clone with LFS

```bash
git lfs install
git clone https://github.com/GenerativeMolMachines/DNAzymesGEN.git
cd DNAzymesGEN
git lfs pull
```

`git lfs pull` replaces the checkpoint and archive pointers with the files. The same step is `scripts/env/pull_lfs.sh`. GitHub's "Download ZIP" does not include those objects: the WGAN checkpoints are about 395 MB each, above the 100 MB limit for an ordinary Git file, so they have to travel through Git LFS. The tables under `Data/`, `generated/`, and `af3/measurements/`, and the structure archives `af3/RS/negative.zip`, `af3/eds_pretrain/apo_holo.zip`, `af3/eds_ft/apo_holo.zip`, `af3/mfe_pretrain/apo_holo.zip`, `af3/mfe_ft/apo_holo.zip`, `af3/sequence_craft/apo_holo.tar.bz2`, and `af3/SC_based_generation/apo_holo.zip`, are already the files themselves.

---

## Environment setup

### GPU environment (TensorFlow / WGAN)

```bash
conda create -n dnazymes-gpu python=3.10 -y
conda activate dnazymes-gpu
conda install -c conda-forge cudatoolkit=11.8 cudnn=8.9 -y
pip install -r requirements-gpu.txt
```

Update `scripts/env/gpu_env.sh` if your conda environment path differs from the default. NUPACK 4 is installed into this environment when MFE filtering is needed. It is not installed by the requirements file.

### Screening environment

The classifier, Levenshtein filter, dot-bracket reader, and arm design use a separate environment. The classifier downloads `zhihan1996/DNABERT-2-117M` on first run.

```bash
conda create -n dnazymes-screen python=3.10 -y
conda activate dnazymes-screen
pip install -r requirements-screen.txt
```

### Embedding environment

The HyenaDNA principal-component plots use `LongSafari/hyenadna-small-32k-seqlen-hf`, loaded by `visualization/run_wgan_embedding_umap_hyena.py`.

```bash
conda create -n dnazymes-embed python=3.10 -y
conda activate dnazymes-embed
pip install -r requirements-embed.txt
```

### AlphaFold 3 measurements

`requirements-af3.txt` installs `gemmi` for `af3/scripts/screen_dnazyme_geometry_in_line.py`. It does not install AlphaFold 3.

```bash
conda create -n dnazymes-af3 python=3.10 -y
conda activate dnazymes-af3
pip install -r requirements-af3.txt
```

`scripts/env/setup_envs.sh` creates all four environments. It does not install NUPACK.

### NUPACK (optional, for MFE filtering and screening)

Download and install [NUPACK 4](https://www.nupack.org/downloads) according to the vendor instructions, then ensure the Python bindings are importable:

```bash
python -c "import nupack; print(nupack.__version__)"
```

NUPACK is required for:

- MFE-filtered generation (`scripts/generation/run_generation.sh`)
- Post-hoc MFE analysis (`scripts/analysis/compute_mfe_*.py`, `scripts/analysis/mfe_bootstrap_test.py`)
- Screening pipeline secondary-structure steps

Unfiltered generation (`scripts/generation/run_generation_unfiltered.sh`) does **not** require NUPACK.

---

## Reproducing the pipeline

Shell scripts resolve paths relative to the repository root and work from any clone location.

### Step 1 — Pre-training

Train WGAN-GP generators on synthetic EDS or MFE datasets:

```bash
# EDS pretrain (→ checkpoints/eds/)
bash improved_wgan_training/run_pretrain.sh eds 0

# MFE pretrain (→ checkpoints/mfe/)
bash improved_wgan_training/run_pretrain.sh mfe 1
```

Or use the orchestrator:

```bash
python scripts/training/run_training.py --scenario eds      # EDS pretrain only
python scripts/training/run_training.py --scenario mfe      # MFE pretrain only
python scripts/training/run_training.py --scenario eds_ft   # EDS pretrain + Sequence Craft finetune
python scripts/training/run_training.py --scenario mfe_ft   # MFE pretrain + Sequence Craft finetune
```

**Published checkpoints** (already in `checkpoints/`):

| Model | Checkpoint | Notes |
|-------|------------|-------|
| EDS pretrain | `checkpoints/eds/model-1400` | Best available EDS snapshot |
| MFE pretrain | `checkpoints/mfe/model-3000` | Lowest train JSD on MFE data |
| EDS finetune | `checkpoints/eds_ft/model-999` | Finetuned on Sequence Craft (549 seq) |
| MFE finetune | `checkpoints/mfe_ft/model-999` | Finetuned on Sequence Craft |
| SC-only pretrain | `checkpoints/sequence_craft/model-700` | Trained from scratch on Sequence Craft |

### Step 2 — Fine-tuning

Fine-tune a pre-trained checkpoint on Sequence Craft:

```bash
bash scripts/training/run_finetune.sh 0 \
  checkpoints/eds_ft \
  checkpoints/eds/model-1400 \
  checkpoints/eds_ft/train.log
```

Parameters: `ITERS=1000`, `SAVE_INTERVAL=100`, learning rate `5e-5` (set inside `gan_language.py` finetune mode).

### Step 3 — Checkpoint evaluation

Compare checkpoints against Sequence Craft n-gram statistics (JSD):

```bash
bash scripts/evaluation/run_evaluation.sh
# → checkpoints/evaluation_results.json
```

### Step 4 — Sequence generation

Generate 250k sequences per model (length filter only, no MFE):

```bash
bash scripts/generation/run_generation_unfiltered.sh
```

Outputs land in `generated/*_nofilter/generated_sequences.csv`.

For MFE-filtered generation (requires NUPACK):

```bash
bash scripts/generation/run_generation.sh
```

Single-model generation:

```bash
cd improved_wgan_training
python generate_sequences.py \
  --label my_run \
  --checkpoint ../checkpoints/eds_ft/model-999 \
  --num-sequences 250000 \
  --no-mfe-filter \
  --skip-mfe-calc
```

### Step 5 — Post-hoc MFE analysis

```bash
python scripts/analysis/compute_mfe_nofilter_comparison.py
python scripts/analysis/mfe_bootstrap_test.py
```

### Step 6 — Screening

Run the hierarchical screening pipeline on generated pools:

```bash
cd screening_pipeline
bash run_all_screening.sh
```

Or score sequences with the LightGBM classifier directly:

```bash
cd screening_pipeline/classifier_new_version
python run_model.py --input /path/to/sequences.csv
```

---

## Key scripts

| Script | Purpose |
|--------|---------|
| `improved_wgan_training/gan_language.py` | WGAN-GP pretrain / finetune for DNA sequences |
| `improved_wgan_training/generate_sequences.py` | Batch sequence generation from checkpoint |
| `improved_wgan_training/evaluate_checkpoints.py` | JSD-based checkpoint comparison |
| `FT/customed_tunning.py` | Alternative fine-tuning entry point |
| `FT/generate.py` | Alternative generation entry point |
| `scripts/training/run_training.py` | End-to-end training orchestrator |
| `scripts/training/run_finetune.sh` | Fine-tune launcher |
| `scripts/generation/run_generation_unfiltered.sh` | Batch unfiltered generation |
| `scripts/generation/eds/algorithm.py` | EDS corpus generator |
| `scripts/generation/mfe/Server_version.ipynb` | MFE corpus generator |
| `scripts/evaluation/run_evaluation.sh` | JSD checkpoint evaluation |
| `scripts/analysis/compute_mfe_nofilter_comparison.py` | Post-hoc MFE comparison |
| `screening_pipeline/run_screening.py` | Screening pipeline driver |
| `screening_pipeline/classifier_new_version/generate_training_sequences.py` | Classifier sequences and labels, without embeddings |

---

## Data sources

| File | Description |
|------|-------------|
| `Data/EDS/distrib_result.csv` | EDS-matched synthetic sequences used for pre-training. The generator is `scripts/generation/eds/algorithm.py`; it writes `result.csv` and does not replace this table |
| `Data/MFE/seq2 - seq2.csv` | MFE-bounded synthetic sequences used for pre-training. The generator is `scripts/generation/mfe/Server_version.ipynb`; it writes `Sequences_postproc.csv` and does not replace this table |
| `Data/Sequence_Craft/SequenceCraft_dataset.csv` | 549 experimentally validated DNAzymes |
| `Data/Negatives/` | Negative control sequences |

---

## Citation

If you use this code or data, please cite:

```bibtex
@inproceedings{golovkin2026insilico,
  title   = {In silico evaluation of pre-training strategies based on synthetic data for functional {DNA} generation},
  author  = {Golovkin, Ivan and Druzhininskii, Stepan and Litunovskiy, Daniil and Taldaev, Amir and Evgeny, Brilenkov and Serov, Nikita},
  booktitle = {ICML 2026 Workshop},
  address = {Seoul, South Korea},
  year    = {2026},
  note    = {Accepted}
}
```

**Paper.** *In silico evaluation of pre-training strategies based on synthetic data for functional DNA generation* — Ivan Golovkin, Stepan Druzhininskii, Daniil Litunovskiy, Amir Taldaev, Brilenkov Evgeny, Nikita Serov. Accepted at an **ICML 2026 workshop**, Seoul.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

The DNA sequence WGAN code in `improved_wgan_training/` is adapted from [Improved Training of Wasserstein GANs](https://github.com/igul222/improved_wgan_training) (image demo scripts are excluded from this repository).
