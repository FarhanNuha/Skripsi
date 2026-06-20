#!/bin/bash
#SBATCH --job-name=tsunami_cnn
#SBATCH --partition=gpu_riset
#SBATCH --qos=tier02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=07:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/job_%A_%a.out
#SBATCH --error=logs/job_%A_%a.err

# ── Environment ──────────────────────────────────────────────
source ~/anaconda3/etc/profile.d/conda.sh   # sesuaikan path conda di HPC
conda activate tsunami_env

# ── Pemetaan array index → arsitektur & window ───────────────
ARCHS=(
    "01_1dconv_decoder"
    "01_1dconv_decoder"
    "01_1dconv_decoder"
    "01_1dconv_decoder"
    "02_1dconv_flat"
    "02_1dconv_flat"
    "02_1dconv_flat"
    "02_1dconv_flat"
    "03_2dconv_decoder"
    "03_2dconv_decoder"
    "03_2dconv_decoder"
    "03_2dconv_decoder"
    "04_2dconv_flat"
    "04_2dconv_flat"
    "04_2dconv_flat"
    "04_2dconv_flat"
)

WINDOWS=(5 10 15 20 5 10 15 20 5 10 15 20 5 10 15 20)

ARCH=${ARCHS[$SLURM_ARRAY_TASK_ID]}
WINDOW=${WINDOWS[$SLURM_ARRAY_TASK_ID]}

echo "========================================"
echo "Job ID      : $SLURM_JOB_ID"
echo "Array Task  : $SLURM_ARRAY_TASK_ID"
echo "Arsitektur  : $ARCH"
echo "Window      : $WINDOW"
echo "Node        : $(hostname)"
echo "GPU         : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "========================================"

# ── Jalankan script training ─────────────────────────────────
cd ~/Tsunami_AI/Neural_Network

python ${ARCH}.py --window ${WINDOW}
