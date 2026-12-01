#!/bin/bash
#SBATCH --job-name=inference-opt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpu_p6
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --constraint=h100
#SBATCH --account=sos@h100
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
INFERENCE_SCRIPT="${PROJECT_DIR}/inference.py"
CHECKPOINT="${CHECKPOINT:-${PROJECT_DIR}/outputs/test_label_merge/best_model.pt}"
INPUT_PATH="${INPUT_PATH:-${PROJECT_DIR}/dataset/data/test}"
MODEL_NAME="$(basename "$(dirname "$CHECKPOINT")")"
OUTPUT_DIR="${PROJECT_DIR}/predictions/${MODEL_NAME}"

# Paramètres ajustables à la soumission :
# BATCH_SIZE=1 sbatch run_inference_optimized.sh   -> moins de VRAM
# BATCH_SIZE=2 sbatch run_inference_optimized.sh   -> débit GPU potentiellement meilleur
# CUDNN_BENCHMARK=1 sbatch ...               -> autotuning cuDNN (plus de warm-up)
# OVERWRITE=1 sbatch run_inference_optimized.sh -> recalculer même les TIFF existants
# Par défaut OVERWRITE=0 : reprise après interruption fichier par fichier.
BATCH_SIZE="${BATCH_SIZE:-1}"
BLEND_MEMORY_MB="${BLEND_MEMORY_MB:-1024}"
HDF5_CACHE_MB="${HDF5_CACHE_MB:-32}"
OVERWRITE="${OVERWRITE:-0}"

mkdir -p "$OUTPUT_DIR"
exec >"$OUTPUT_DIR/slurm-${SLURM_JOB_ID:-manual}.out" \
     2>"$OUTPUT_DIR/slurm-${SLURM_JOB_ID:-manual}.err"

echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Checkpoint   : $CHECKPOINT"
echo "Entrée       : $INPUT_PATH"
echo "Sortie       : $OUTPUT_DIR"
echo "Batch        : $BATCH_SIZE"
echo "Recalcul     : $([[ "$OVERWRITE" == "1" ]] && echo oui || echo non)"

for required_file in "$INFERENCE_SCRIPT" "$CHECKPOINT"; do
    if [[ ! -f "$required_file" ]]; then
        echo "Erreur : fichier introuvable : $required_file" >&2
        exit 1
    fi
done
if [[ ! -e "$INPUT_PATH" ]]; then
    echo "Erreur : entrée introuvable : $INPUT_PATH" >&2
    exit 1
fi

module purge
module load arch/h100 pytorch-gpu/py3/2.7.0

echo "Python utilisé : $(which python)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-non défini}"

# Quand Slurm fournit un espace temporaire local, on y place les memmaps de
# fusion seulement s'ils dépassent le plafond RAM.
EXTRA_ARGS=()
if [[ "$OVERWRITE" == "1" ]]; then
    EXTRA_ARGS+=(--overwrite)
fi
if [[ "${CUDNN_BENCHMARK:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--cudnn-benchmark)
fi
if [[ -n "${SCRATCH_DIR:-${SLURM_TMPDIR:-}}" ]]; then
    EXTRA_ARGS+=(--scratch-dir "${SCRATCH_DIR:-$SLURM_TMPDIR}")
fi

cd "$PROJECT_DIR"
srun python -u "$INFERENCE_SCRIPT" \
    --checkpoint "$CHECKPOINT" \
    --input "$INPUT_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --patch-batch-size "$BATCH_SIZE" \
    --overlap 0.25 \
    --amp-dtype bfloat16 \
    --blend-mode gaussian \
    --compile-mode default \
    --blend-memory-mb "$BLEND_MEMORY_MB" \
    --hdf5-cache-mb "$HDF5_CACHE_MB" \
    --prefetch \
    --pin-memory \
    "${EXTRA_ARGS[@]}"
