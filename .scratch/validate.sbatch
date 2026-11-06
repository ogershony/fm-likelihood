#!/bin/bash
#SBATCH -A tritondroids
#SBATCH -p normal
#SBATCH --gres=rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o /home/ogershony/fm-likelihood/.scratch/validate_%j.log
cd /home/ogershony/fm-likelihood
.venv/bin/python scripts/validate_smolvla.py --out results 2>&1 | grep --line-buffered -v -i "warn\|Loading weights\|Fetching\|ctypes\|FFmpeg version\|^\s*$"
