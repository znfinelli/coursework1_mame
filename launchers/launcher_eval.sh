#!/bin/bash
#SBATCH --qos=debug
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --job-name="mame-eval"
#SBATCH --chdir=.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

mkdir -p logs

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning

CONFIG_PATH=${1:?Usage: sbatch ... launcher_eval.sh <config> <checkpoint> [split]}
CHECKPOINT_PATH=${2:?Usage: sbatch ... launcher_eval.sh <config> <checkpoint> [split]}
SPLIT=${3:-test}

python scripts/evaluate.py --config "$CONFIG_PATH" --checkpoint "$CHECKPOINT_PATH" --split "$SPLIT"

