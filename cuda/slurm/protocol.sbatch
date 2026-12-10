#!/bin/bash
# The paper's protocol (cuda/tools/paper_protocol.sh: 10 timed runs, the authors' 8- and 16-bit kernels and every
# step of our method up to the current best) on one GPU of a JRC-AI partition, after the build and both self-tests.
#   sbatch -p A5000 cuda/slurm/protocol.sbatch          (also A4500, A100, RTX3090, A6000)
#   sbatch -p A5000 --export=ALL,IMGDIR=cuda/data/real_ext,SUFFIX=-ext cuda/slurm/protocol.sbatch   (generality set)
# Output: cuda/results/paper_format/JRCAI-<partition>/ (raw.csv, devinfo.txt, meta.txt, run.log) + selftest logs,
# read by cuda/tools/paper_charts.py next to Desktop-RTX5060.
#SBATCH --job-name=mt16-proto
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
LABEL="JRCAI-${SLURM_JOB_PARTITION:-local}${SUFFIX:-}"
OUT="cuda/results/paper_format/$LABEL"
mkdir -p "$OUT"
echo "== job ${SLURM_JOB_ID:-?}, partition ${SLURM_JOB_PARTITION:-?}, $(date -Is)"
cat COMMIT 2>/dev/null || true
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm,clocks.max.mem,clocks.sm,pstate,temperature.gpu --format=csv | tee "$OUT/gpu.csv"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
if [ -z "${CUDA_HOME:-}" ]; then
  PATHNVCC=$(command -v nvcc || true)
  [ -n "$PATHNVCC" ] && PATHNVCC=$(dirname "$(dirname "$(readlink -f "$PATHNVCC")")")
  for c in /usr/local/cuda-12.1 /usr/local/cuda-12.4 /usr/local/cuda-12.8 /usr/local/cuda $PATHNVCC; do
    if "$c/bin/nvcc" --version >/dev/null 2>&1; then CUDA_HOME=$c; break; fi
  done
fi
export CUDA_HOME=${CUDA_HOME:?no working CUDA toolkit found}
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -1 | tee "$OUT/toolchain.txt"
gcc --version | head -1 | tee -a "$OUT/toolchain.txt"
# Each job builds into its own folder: jobs run at the same time on nodes with different glibc versions, and a
# shared cuda/build/ let one node's binary replace another's mid-run (2026-12-10).
export BUILD_DIR="cuda/build/job-${SLURM_JOB_ID:-local}"   # relative: no home path in meta.txt
bash cuda/build.sh > "$OUT/build.log" 2>&1 || { tail -30 "$OUT/build.log"; exit 1; }
bash cuda/build.sh assert > "$OUT/build_assert.log" 2>&1 || { tail -30 "$OUT/build_assert.log"; exit 1; }
B="$BUILD_DIR/maxtree_bench"
rc=0
for bin in "$B" "${B}_assert"; do
  echo "== selftest $(basename $bin) $(date -Is)"
  $bin --selftest > "$OUT/selftest_$(basename $bin).txt" 2>&1 || rc=1
  tail -1 "$OUT/selftest_$(basename $bin).txt"
done
[ "$rc" = 0 ] || { echo "SELFTEST FAILED: no benchmark"; exit 1; }
[ "${QUICK:-0}" = 1 ] && exit 0
echo "== protocol $(date -Is)"
bash cuda/tools/paper_protocol.sh "$LABEL" "$B" "${REPS:-10}"
echo "== done $(date -Is)"
