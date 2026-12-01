#!/bin/bash
#SBATCH --job-name=postprocess_3d
#SBATCH --qos=qos_cpu-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --account=sos@cpu
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=slurm-post-%j.out
#SBATCH --error=slurm-post-%j.err
module load arch/h100 pytorch-gpu
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Activate your Python environment here if needed.
# module load ...
# source .../bin/activate

# Avoid oversubscribing CPUs when running multiple Python workers.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

srun python -u postprocess_3d_tiff.py ./predictions/test_label_merge/ \
    --workers 10 \
    --min-size 5000 \
    --connectivity 6 \
    --sigma 1.0 \
    --opening 2 \
    --closing 2 \
    --max-hole-size 5000 \
    --min-relative-size 0.10 \
    --keep-top-k 2 \
    --trim-memory \
    --final-components
    #--overwrite
