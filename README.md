# Closing the 16-Bit Gap in GPU Max-Tree Construction

Code, data scripts and raw results of the article
**"Closing the 16-Bit Gap in GPU Max-Tree Construction: Packed Records, Jump Pointers and a Min-Pooling Skeleton"**
(Omar S. Almutairi, KFUPM, 2026), which builds on Blin et al., *Max-Tree Computation on GPUs*, IEEE TPDS 33(12), 2022
([doi:10.1109/TPDS.2022.3158488](https://doi.org/10.1109/TPDS.2022.3158488)).

The GPU max-tree of Blin et al. is fast on 8-bit images but 27-34x slower on 16-bit ones. The article profiles why
(border merging: a latency-bound walk of parent chains that are far longer at 16 bits) and removes most of the gap in
six exact steps that keep the authors' tile-and-merge algorithm. The final method (`TILE32 pk 1df j sk ov`) is
**2.49-3.56x faster than the authors' 16-bit kernel and 2.25-3.35x faster than their best 16-bit variant** on 21 real
16-bit images and six NVIDIA GPUs, faster on every image of every GPU, with every output identical bit for bit to a
CPU reference. The article source is in [`paper/`](paper/).

## Results at a glance

| GPU | SMs | vs authors' Base | vs authors' best | worst image | throughput (MPix/s) |
|---|---:|---:|---:|---:|---:|
| RTX 5060 (desktop, Windows) | 30 | 3.56x | 3.35x | 1.54x | 1,150 |
| RTX A4500 | 56 | 2.51x | 2.28x | 1.24x | 848 |
| RTX A5000 | 64 | 2.88x | 2.69x | 1.44x | 1,078 |
| RTX 3090 | 82 | 2.73x | 2.29x | 1.38x | 1,136 |
| RTX A6000 | 84 | 2.61x | 2.26x | 1.44x | 1,078 |
| A100 SXM4 | 108 | 2.49x | 2.25x | 1.16x | 1,138 |

Kernel time including the input copy, median of 10 runs, geometric mean over 21 images (the original paper's
protocol). Raw data: [`cuda/results/paper_format/`](cuda/results/paper_format/); charts in the original paper's style:
[`docs/figures/paper_comparison/`](docs/figures/paper_comparison/) and
[`docs/figures/hardware_report/`](docs/figures/hardware_report/).

**Generality (41 more images, six families: astronomy, elevation, microscopy, medical, satellite, synthetic).** The
final method is faster than the authors' Base on every one of the 30 real new images on five GPUs (geometric
mean 2.43x RTX 5060, 2.23x A5000, 2.04x A6000, 2.13x RTX 3090, 1.83x A100), exact in all 2,706 rows (incl. a second
A6000 node whose slow host copy gives 1.46x: the node matters as well as the GPU).
The gain follows the shape of the max-tree, not the type of image: it grows with levels, depth and nodes per pixel and
falls with the share of pixels in nodes that cross tile edges. The only losses are synthetic extremes on the cluster
GPUs (a one-chain ramp, 0.56-0.89x, bound by the input transfer; 1.78x on the RTX 5060, whose copy is faster). Tables: [`cuda/results/generality/summary.md`](cuda/results/generality/summary.md);
figures: [`docs/figures/generality/`](docs/figures/generality/).

## Repository map

| Path | Contents |
|---|---|
| `cuda/third_party/blin/` | The authors' CUDA kernels (GPL-3.0, their commit `ca50417`), with our porting fixes (see its README) |
| `cuda/c2f/maxtree_c2f.cu` | **Our kernels**: Design A steps (a)-(f) (`maxtree_qt`), Design B coarse-to-fine (`maxtree_c2f`), per-image chooser (`maxtree_auto`); compiled with the authors' kernels as one translation unit |
| `cuda/bench/maxtree_bench.cu` | Benchmark driver: device info, self-test, benchmark of every variant with exactness check, CSV output |
| `cuda/bench/maxtree_ref.hpp` | CPU reference (Berger et al. union-find), brute-force definition, canonical form |
| `cuda/build.sh`, `cuda/build.cmd` | Builds for Linux (CUDA 12.1-12.8, GCC) and Windows (CUDA >= 12.8, MSVC) |
| `cuda/slurm/` | SLURM jobs: build in the job, both self-tests, the protocol (`protocol.sbatch`); diagnostics (`linkstats.sbatch`) |
| `cuda/tools/` | Image download and preparation, the protocol script, chart scripts |
| `cuda/results/` | Raw results behind every number of the article (`paper_format/<machine>/` = protocol runs) |
| `paper/` | The article (IEEEtran LaTeX), its figures and the scripts that draw them and print every quoted number |
| `research/merge_study/` | The CPU design study of the border merge (Section VIII-E of the article) and its outputs |
| `docs/figures/` | Charts in the original paper's types for all six machines, and extra cross-hardware figures |

## Requirements

- An NVIDIA GPU with compute capability 8.0 or newer (tested: sm_80, sm_86, sm_120) and a CUDA toolkit 12.1 or newer
  (12.8 or newer for Blackwell / sm_120).
- Linux: GCC 11 or newer. Windows: MSVC 2022 Build Tools.
- Python 3 with numpy and tifffile (images), pandas and matplotlib (figures), seaborn (`paper_charts.py`).

## 1. Build

```bash
bash cuda/build.sh            # Linux -> cuda/build/maxtree_bench (CUDA_HOME defaults to /usr/local/cuda-12.1)
bash cuda/build.sh assert     # with device assertions -> cuda/build/maxtree_bench_assert
```
```bat
cuda\build.cmd                & rem Windows -> cuda\build\maxtree_bench.exe (set CUDA_PATH; MSVC 2022)
cuda\build.cmd assert
```
Other build options: `stats` (diagnostic counters: link attempts per zip, jumps), `cas` (compare-and-swap links).

## 2. Check correctness first

```bash
cuda/build/maxtree_bench --devinfo
cuda/build/maxtree_bench --selftest          # every variant on 2,640 random images: must print "0 failures"
cuda/build/maxtree_bench_assert --selftest
```

## 3. Get the images

```bash
bash cuda/tools/download_real_images.sh      # ~640 MB from the public sources -> cuda/data/real/*.pgm (21 files)
python3 cuda/tools/make_images.py cuda/data  # optional synthetic images
```
Sources and licences of the 21 images (CT, MRI, Sentinel-2, 15 native 16-bit photographs) are in
[`cuda/REAL_IMAGES.md`](cuda/REAL_IMAGES.md). The script checks the medical volumes by SHA-256; image sizes and
distinct-level counts can be compared with [`cuda/results/real_features.csv`](cuda/results/real_features.csv).

Generality set (41 more images, ~1.1 GB of downloads; sources and licences in [`cuda/EXT_IMAGES.md`](cuda/EXT_IMAGES.md)):
```bash
bash cuda/tools/download_ext_images.sh                                           # -> cuda/data/real_ext/*.pgm
IMGDIR=cuda/data/real_ext bash cuda/tools/paper_protocol.sh MY-GPU-ext cuda/build/maxtree_bench
sbatch -p <partition> --export=ALL,IMGDIR=cuda/data/real_ext,SUFFIX=-ext cuda/slurm/protocol.sbatch   # SLURM
python3 cuda/tools/tree_descriptors.py cuda/results/generality/tree_descriptors.csv cuda/data/real/*.pgm cuda/data/real_ext/*.pgm
python3 cuda/tools/generality_report.py > cuda/results/generality/summary.md    # tables + docs/figures/generality/
```

## 4. Reproduce the results

One image, the final method against the authors' kernels:
```bash
cuda/build/maxtree_bench cuda/data/real/photo16_deer.pgm --only 16 --reps 10 \
    --variant "CUDA_BASE_HDR,CUDA_HALO_HDR,CUDA_BASE_HDR+grid,TILE32 pk 1df j sk ov"
```
The full protocol of the article (21 images, 11 variants, 10 runs; 10-20 minutes per GPU):
```bash
bash cuda/tools/paper_protocol.sh MY-GPU cuda/build/maxtree_bench      # -> cuda/results/paper_format/MY-GPU/raw.csv
sbatch -p <partition> cuda/slurm/protocol.sbatch                        # SLURM: build + self-tests + protocol
```
Every row of `raw.csv` has a `mismatches` column; a run is only valid with 0 mismatches.

| Variant name | What it is |
|---|---|
| `CUDA_BASE_HDR`, `CUDA_HALO_HDR` | The authors' 16-bit Base and Halo kernels |
| `CUDA_BASE_HDR+grid` | The authors' 16-bit Base with their grid simplification enabled (commented out in their 16-bit code) |
| `CUDA_BASE`, `CUDA_OPTIM_1D`, `CUDA_OPTIM_1D+grid` | The authors' 8-bit kernels (run on the image shifted to 8 bits) |
| `TILE32`, `TILE32 pk` | Step (a) square tiles, one border launch; (b) + packed 64-bit record, one `atomicMin` per link |
| `TILE32 pk 1df` | (c) + column pre-pass (8 threads per column) and in-tile edge filter |
| `TILE32 pk 1df j` | (d) + jump pointers in the record's free bits |
| `TILE32 pk 1df j sk` | (e) + min-pooling skeleton and border segments in tile order |
| `TILE32 pk 1df j sk ov` | (f) + copy-compute overlap: **the final method** |
| `C2F sq pk` | Design B, coarse-to-fine |

The other variants in the driver are the exact ideas evaluated in the article's negative-results table; they are kept
so that those numbers can be reproduced.

## 5. Figures and the article

```bash
python3 paper/make_figures_rtx5060.py           # fig_progress, fig_images, fig_bitdepth + the RTX 5060 numbers
python3 paper/make_figures.py                   # fig_hardware, fig_zips + every cross-hardware number
python3 cuda/tools/paper_charts.py              # original paper's chart types, all machines -> docs/figures/paper_comparison/
python3 cuda/tools/hw_report_figs.py            # extra cross-hardware figures -> docs/figures/hardware_report/
cd paper && tectonic main.tex                   # or pdflatex main.tex (twice); IEEEtran journal class
```

## Licence

GPL-3.0 (see [`LICENSE`](LICENSE)). The authors' kernels in `cuda/third_party/blin/` are GPL-3.0; our CUDA file includes
them in one translation unit, so the whole program is distributed under the same licence. Copyright of the authors'
files remains with their authors; copyright of the remaining code is held by Omar S. Almutairi. The benchmark images are
not part of this repository; their sources and licences are listed in `cuda/REAL_IMAGES.md`.

## Citation

O. S. Almutairi, "Closing the 16-Bit Gap in GPU Max-Tree Construction: Packed Records, Jump Pointers and a Min-Pooling
Skeleton," KFUPM, Dec. 2026 (see `CITATION.cff`). Base paper: N. Blin, E. Carlinet, F. Lemaitre, L. Lacassagne and
T. Géraud, "Max-Tree Computation on GPUs," IEEE Trans. Parallel Distrib. Syst., vol. 33, no. 12, pp. 3520-3531, 2022.
