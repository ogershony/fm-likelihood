#!/bin/bash
#SBATCH -A tritondroids
#SBATCH -p normal
#SBATCH --gres=rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH -J sig-offline
#SBATCH -o /home/ogershony/fm-likelihood/benchmarks/libero/results/logs/%x_%j.log
cd /home/ogershony/fm-likelihood
.venv/bin/python benchmarks/libero/signals_offline.py ${EXTRA} 2>&1 | grep --line-buffered -v -i "warn\|Loading weights\|Fetching\|ctypes\|^\s*$"
exit ${PIPESTATUS[0]}
