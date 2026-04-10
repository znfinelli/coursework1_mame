#!/bin/bash
#SBATCH --qos=debug
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name="mame-cnn"
#SBATCH --chdir=.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

mkdir -p logs

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning

CONFIG_PATH=${1:?Usage: sbatch ... launcher_train.sh configs/<config>.yaml}
RUN_NAME=${2:-}

if [ -n "$RUN_NAME" ]; then
  python scripts/train.py --config "$CONFIG_PATH" --run-name "$RUN_NAME"
else
  python scripts/train.py --config "$CONFIG_PATH"
fi

