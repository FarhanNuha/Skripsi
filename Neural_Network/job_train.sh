#!/bin/bash
#SBATCH --job-name=tsunami_train
#SBATCH --partition=gpu_riset
#SBATCH --qos=tier02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=07:00:00
#SBATCH --array=0-15
#SBATCH --output=../logs/train_%A_%a.out
#SBATCH --error=../logs/train_%A_%a.err

module load nvhpc/25.3
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tsunami_env

# ── Pemetaan array index -> notebook & window ────────────────────────
NOTEBOOKS=(
    "01_1dconv_decoder" "01_1dconv_decoder" "01_1dconv_decoder" "01_1dconv_decoder"
    "02_1dconv_flat"    "02_1dconv_flat"    "02_1dconv_flat"    "02_1dconv_flat"
    "03_2dconv_decoder" "03_2dconv_decoder" "03_2dconv_decoder" "03_2dconv_decoder"
    "04_2dconv_flat"    "04_2dconv_flat"    "04_2dconv_flat"    "04_2dconv_flat"
)
WINDOWS=(5 10 15 20  5 10 15 20  5 10 15 20  5 10 15 20)

NB=${NOTEBOOKS[$SLURM_ARRAY_TASK_ID]}
WINDOW=${WINDOWS[$SLURM_ARRAY_TASK_ID]}

echo "========================================"
echo "Job ID      : $SLURM_JOB_ID"
echo "Array Task  : $SLURM_ARRAY_TASK_ID"
echo "Notebook    : ${NB}.ipynb"
echo "Window      : $WINDOW"
echo "Node        : $(hostname)"
echo "GPU         : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "========================================"

# ── Output notebook hasil eksekusi (untuk debugging/log lengkap) ──────
OUT_DIR="executed"
mkdir -p "$OUT_DIR"
OUT_NB="${OUT_DIR}/${NB}_w${WINDOW}.ipynb"

# ── Jalankan via papermill, inject WINDOW_LENGTH ──────────────────────
papermill "${NB}.ipynb" "$OUT_NB" \
    -p WINDOW_LENGTH "$WINDOW" \
    --log-output \
    --request-save-on-cell-execute
