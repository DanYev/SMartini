#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH -o free_energy/work/slurm_logs/fe.%A.out
#SBATCH -e free_energy/work/slurm_logs/fe.%A.err

set -euo pipefail

# Load GROMACS (AVX2-compatible across nodes; override via GMX_MODULE if desired)
module load "${GMX_MODULE:-gromacs-2023.3-openmpi-cuda-qx}"
if command -v mamba >/dev/null 2>&1; then
    eval "$(mamba shell hook --shell bash)"
    mamba activate smartini
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate smartini
else
    export PATH="/home/dyangali/.conda/envs/smartini/bin:${PATH}"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

echo "Job started at: $(date)" >&2
echo "Host: $(hostname)" >&2
echo "GROMACS: $(which gmx || which gmx_mpi)" >&2
echo "Python: $(which python)" >&2
echo "Command: python $*" >&2

python "$@"

echo "Job completed at: $(date)" >&2
