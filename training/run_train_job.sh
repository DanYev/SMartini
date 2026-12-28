#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH -o training/slurm_logs/train_gnn.%A.out
#SBATCH -e training/slurm_logs/train_gnn.%A.err

set -euo pipefail

if command -v mamba >/dev/null 2>&1; then
    eval "$(mamba shell hook --shell bash)"
    mamba activate smartini
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate smartini
else
    export PATH="/home/dyangali/.conda/envs/smartini/bin:${PATH}"
fi

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "Job started at: $(date)" >&2
echo "Host: $(hostname)" >&2
echo "Python: $(which python)" >&2
echo "Command: python training/train_bead_gnn.py $*" >&2

python "${REPO_ROOT}/training/train_bead_gnn.py" "$@"

echo "Job completed at: $(date)" >&2
