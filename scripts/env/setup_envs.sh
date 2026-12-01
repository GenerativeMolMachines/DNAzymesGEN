#!/usr/bin/env bash
# Create the four conda environments used by this repository.
# NUPACK 4 is not installed here. Add it to dnazymes-gpu when MFE filtering is needed.
set -euo pipefail
cd "$(dirname "$0")/../.."

conda create -n dnazymes-gpu python=3.10 -y
conda install -n dnazymes-gpu -c conda-forge cudatoolkit=11.8 cudnn=8.9 -y
conda run -n dnazymes-gpu pip install -r requirements-gpu.txt

conda create -n dnazymes-screen python=3.10 -y
conda run -n dnazymes-screen pip install -r requirements-screen.txt

conda create -n dnazymes-embed python=3.10 -y
conda run -n dnazymes-embed pip install -r requirements-embed.txt

conda create -n dnazymes-af3 python=3.10 -y
conda run -n dnazymes-af3 pip install -r requirements-af3.txt
