#!/bin/bash
# The paper's benchmark protocol (Blin et al. 2022, Sec. 6) on one machine, in a format the chart script reads.
#
#   bash cuda/tools/paper_protocol.sh LABEL [BENCH_EXE] [REPS]
#   IMGDIR=cuda/data/real_ext bash cuda/tools/paper_protocol.sh LABEL-ext ...   (other image folder; default cuda/data/real)
#     LABEL      short hardware name, e.g. "Desktop-RTX5060" or "JRCAI-A100" (used as folder name and chart label)
#     BENCH_EXE  path to maxtree_bench (default: cuda/build/maxtree_bench.exe; on Linux build it with nvcc as in
#                cuda/README.md and pass the path)
#     REPS       timed runs per variant (default 10, as the paper: "Benchmarks have been run 10 times")
#
# Output: cuda/results/paper_format/LABEL/raw.csv (one row per image x variant: median, mean, std, min of the kernel
# time, mean and std of the wall time, phase times of our variants, exactness), devinfo.txt, meta.txt, run.log.
# Then: python cuda/tools/paper_charts.py   (draws every machine found under cuda/results/paper_format/).
#
# Variants: the paper's 8-bit kernels (Base, Optim 1D; 8-bit image = f >> 8), the authors' 16-bit kernels (Base,
# Halo, Base+grid), and ours: Design A (TILE32 pk 1df), + jumps (TILE32 pk 1df j), + skeleton and tile-by-tile
# border order (TILE32 pk 1df j sk), + copy overlap = the current best (TILE32 pk 1df j sk ov), Design B (C2F sq pk).
set -u
cd "$(dirname "$0")/../.."
LABEL="${1:?usage: paper_protocol.sh LABEL [BENCH_EXE] [REPS]}"
EXE="${2:-cuda/build/maxtree_bench.exe}"
REPS="${3:-10}"
IMGDIR="${IMGDIR:-cuda/data/real}"
OUT="cuda/results/paper_format/$LABEL"
mkdir -p "$OUT"
rm -f "$OUT/raw.csv" "$OUT/run.log"
"$EXE" --devinfo > "$OUT/devinfo.txt" 2>&1
{
  echo "label: $LABEL"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git: $(git rev-parse --short HEAD 2>/dev/null) $(git status --porcelain 2>/dev/null | grep -q . && echo '(uncommitted changes)')"
  echo "bench: $EXE, reps $REPS"
  echo "images: $IMGDIR ($(ls "$IMGDIR"/*.pgm | wc -l) files)"
  echo "host: $(uname -a 2>/dev/null)"
} > "$OUT/meta.txt"
V8="CUDA_BASE,CUDA_OPTIM_1D,CUDA_OPTIM_1D+grid"
V16="CUDA_BASE_HDR,CUDA_HALO_HDR,CUDA_BASE_HDR+grid,TILE32 pk 1df,TILE32 pk 1df j,TILE32 pk 1df j sk,TILE32 pk 1df j sk ov,C2F sq pk"
for f in "$IMGDIR"/*.pgm; do
  echo "== $f" | tee -a "$OUT/run.log"
  "$EXE" "$f" --reps "$REPS" --variant "$V8,$V16" --csv "$OUT/raw.csv" >> "$OUT/run.log" 2>&1
done
rows=$(($(wc -l < "$OUT/raw.csv") - 1))
bad=$(awk -F, 'NR>1 && $10!=0' "$OUT/raw.csv" | wc -l)
echo "rows: $rows, rows with mismatches: $bad" | tee -a "$OUT/meta.txt"
