# Authors' CUDA kernels (Blin et al. 2022)

Copied from https://gitlab.lre.epita.fr/nblin/max-tree, commit `ca50417` (2022-03-25), directory `src/`.
Only the CUDA files are here; the host library (Pylene images, TBB, CPU baselines, Google Benchmark driver) is
replaced by our own driver in `cuda/bench/`. License: GPL-3.0 (`LICENSE.txt`); everything built from these files is
distributed under GPL-3.0 as well.

Our changes to these files are marked `[ours]` in the source and listed, with the full diff against the original
files, in `MODIFICATIONS.md`.

Porting notes (no source change needed):
- Build with CUDA >= 12.8 for the RTX 5060 (sm_120); we use CUDA 13.1.2 and MSVC 14.44 (`cuda/build.cmd`).
- `maxtree.cuh` picks the `info_t` byte layout with GCC's `__BYTE_ORDER__` macros, which MSVC does not define.
  Without them the preprocessor picks the big-endian branch (both sides are 0) and the build fails. The build
  script defines them on the command line (`-D__BYTE_ORDER__=1234 ...`).
- `{fmt}` is only used to print CUDA errors; `cuda/shim/fmt/core.h` replaces it.
