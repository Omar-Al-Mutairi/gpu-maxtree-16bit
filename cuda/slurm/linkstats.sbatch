#!/bin/bash
# Diagnostic build (link counts and zip-length histogram of the border merge) on a few photos, one GPU.
#   sbatch -p A100 cuda/slurm/linkstats.sbatch
# Output: cuda/results/paper_format/JRCAI-<partition>/linkstats.txt
#SBATCH --job-name=mt16-stats
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
OUT="cuda/results/paper_format/JRCAI-${SLURM_JOB_PARTITION:-local}"
mkdir -p "$OUT"
if [ -z "${CUDA_HOME:-}" ]; then
  PATHNVCC=$(command -v nvcc || true)
  [ -n "$PATHNVCC" ] && PATHNVCC=$(dirname "$(dirname "$(readlink -f "$PATHNVCC")")")
  for c in /usr/local/cuda-12.1 /usr/local/cuda-12.4 /usr/local/cuda-12.8 /usr/local/cuda $PATHNVCC; do
    if "$c/bin/nvcc" --version >/dev/null 2>&1; then CUDA_HOME=$c; break; fi
  done
fi
export CUDA_HOME=${CUDA_HOME:?no working CUDA toolkit found}
export PATH="$CUDA_HOME/bin:$PATH"
bash cuda/build.sh stats > /dev/null 2>&1 || { echo "stats build failed"; exit 1; }
{
  nvidia-smi --query-gpu=name --format=csv,noheader
  for img in photo16_spider_web photo16_deer photo16_big_building photo16_cathedral; do
    for v in "TILE32 pk 1df j" "TILE32 pk 1df j sk ov"; do
      echo "== $img / $v"
      cuda/build/maxtree_bench_stats "cuda/data/real/$img.pgm" --reps 1 --no-check --only 16 --variant "$v" | grep -E "^\s*\[|zips [0-9]|^TILE32|k=0"
    done
  done
} > "$OUT/linkstats.txt" 2>&1
echo done
