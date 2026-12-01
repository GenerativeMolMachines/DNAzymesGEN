#!/usr/bin/env bash
# Replace Git LFS pointers in this working copy with the checkpoint and archive files.
set -euo pipefail
cd "$(dirname "$0")/../.."
git lfs install --local
git lfs pull
echo "Checkpoints and zip archives are files in this working copy."
