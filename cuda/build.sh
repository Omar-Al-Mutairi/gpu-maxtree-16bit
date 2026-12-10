#!/usr/bin/env bash
# Build the benchmark on Linux (Linux twin of cuda/build.cmd). Used on the JRCAI cluster inside a SLURM job.
#   bash cuda/build.sh                -> cuda/build/maxtree_bench               (release, device asserts off)
#   bash cuda/build.sh assert         -> cuda/build/maxtree_bench_assert        (device asserts on, for correctness runs)
#   bash cuda/build.sh paired         -> cuda/build/maxtree_bench_paired        (experiment: paired loads in the chain walk)
#   bash cuda/build.sh paired_assert  -> both
#   bash cuda/build.sh cas            -> cuda/build/maxtree_bench_cas           (packed records linked with CAS, A/B for A2)
#   bash cuda/build.sh stats          -> cuda/build/maxtree_bench_stats         (diagnostic counters: jumps, link attempts)
# CUDA_HOME defaults to /usr/local/cuda-12.1: on the JRCAI nodes /usr/bin/nvcc is broken ("cicc not found") and the
# drivers (550-580) run 12.1 code. Targets: sm_80 (A100) + sm_86 (RTX 3090 / A6000 / A5000 / A4500), plus sm_120
# (RTX 5060, Blackwell) when nvcc >= 12.8. PTX for the newest target is embedded too, so newer GPUs can JIT it.
set -euo pipefail

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.1}"
NVCC="$CUDA_HOME/bin/nvcc"
[ -x "$NVCC" ] || { echo "nvcc not found under $CUDA_HOME" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${BUILD_DIR:-$HERE/build}"   # BUILD_DIR: per-job folder on the cluster (nodes differ in glibc)
mkdir -p "$OUT"

NAME=maxtree_bench
NDEBUG=-DNDEBUG
EXTRA=()
case "${1:-}" in
  "") ;;
  assert) NAME=maxtree_bench_assert; NDEBUG= ;;
  paired) NAME=maxtree_bench_paired; EXTRA=(-DMAXTREE_PAIRED_LOADS=1) ;;
  cas) NAME=maxtree_bench_cas; EXTRA=(-DPK_USE_CAS=1) ;;
  stats) NAME=maxtree_bench_stats; EXTRA=(-DPK_JUMP_STATS=1) ;;
  paired_assert) NAME=maxtree_bench_paired_assert; NDEBUG=; EXTRA=(-DMAXTREE_PAIRED_LOADS=1) ;;
  *) echo "usage: $0 [assert|paired|cas|stats|paired_assert]" >&2; exit 1 ;;
esac

# nvcc release, e.g. "release 12.1," -> 1201
VER=$("$NVCC" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
read -r VMAJ VMIN <<<"$VER"
ARCH=(-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86)
if [ $((VMAJ * 100 + VMIN)) -ge 1208 ]; then
  ARCH+=(-gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120)
else
  ARCH+=(-gencode arch=compute_86,code=compute_86)
fi

# c2f/maxtree_c2f.cu includes third_party/blin/all.cu: one translation unit for their kernels and ours.
# No __BYTE_ORDER__ defines here: GCC defines them itself (build.cmd needs them for MSVC).
"$NVCC" -std=c++20 -O3 -lineinfo $NDEBUG "${EXTRA[@]}" \
  "${ARCH[@]}" \
  --expt-relaxed-constexpr -Xptxas -warn-spills \
  -Xcompiler -Wall \
  -I "$HERE/shim" \
  "$HERE/c2f/maxtree_c2f.cu" "$HERE/bench/maxtree_bench.cu" \
  -o "$OUT/$NAME"
echo "built $OUT/$NAME (nvcc $VMAJ.$VMIN)"
