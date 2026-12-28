#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -o training/slurm_logs/cg.%A.out
#SBATCH -e training/slurm_logs/cg.%A.err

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "Job started at: $(date)" >&2
echo "Host: $(hostname)" >&2
echo "Python: $(which python)" >&2
echo "Command: python $*" >&2

python "$@"

echo "Job completed at: $(date)" >&2
