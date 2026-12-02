# Comparison with the paper, in the paper's own chart types

Blin et al., "Max-Tree Computation on GPUs", IEEE TPDS 33(12), 2022, Sec. 6: Fig. 12 (throughput bars per hardware),
Fig. 13 (processing-time ratio to a baseline), Table 2 (time per kernel), Table 3 (16-bit vs 8-bit). Everything here
is regenerated from data; nothing is drawn by hand.

| File | Paper counterpart | What it shows |
|---|---|---|
| `fig12_kernel.png` | Fig. 12 | GPix/s per image (satellite, medical, photo rows), grouped by machine, one bar per algorithm, value labels, error bars = std of the 10 timed runs; kernels only |
| `fig12_transfers.png` | Fig. 12 ("with mem. transfers") | the same for the 16-bit variants, wall time (transfers and allocation included) |
| `fig12_classes_kernel.png` | Fig. 12 | the same per image class (all images of a class processed as one set) |
| `fig13_ratio.png` | Fig. 13 | time relative to the authors' 16-bit Base (lower is better), dashed line at 1, mean over the images of a class, error bars = std over images (the paper averaged over machines) |
| `table3_style.md`, `table3_penalty.png` | Table 3 | 8-bit vs 16-bit throughput per image; how many times slower 16-bit is than the authors' 8-bit Base, next to the paper's 27-34x |
| `table2_style.md` | Table 2 | time per kernel of our best variant: copy-in, local trees, global merge, flatten |
| `data_long.csv`, `table2_style.csv`, `table3_style.csv` | | every plotted value (the chart inputs) |

Inputs: `cuda/results/paper_format/<MACHINE>/raw.csv` (one folder per machine, from `cuda/tools/paper_protocol.sh`)
and `cuda/results/paper_format/paper_reference.csv` (the paper's published numbers, transcribed).

## Regenerate, and add another machine

```bash
bash cuda/tools/paper_protocol.sh Desktop-RTX5060        # about 20 minutes for 21 images x 11 variants x 10 runs
python cuda/tools/paper_charts.py                         # redraws everything for every machine folder present
```

On a Linux GPU server (e.g. the cluster of the SDAIA-KFUPM Joint Research Center for Artificial Intelligence (JRC-AI)), from the repository root:

```bash
mkdir -p cuda/build
nvcc -std=c++20 -O3 -lineinfo -DNDEBUG -arch=native --expt-relaxed-constexpr -I cuda/shim \
     cuda/c2f/maxtree_c2f.cu cuda/bench/maxtree_bench.cu -o cuda/build/maxtree_bench
cuda/build/maxtree_bench --selftest                      # must report 0 failures before any timing
bash cuda/tools/paper_protocol.sh JRCAI-<GPU> cuda/build/maxtree_bench
```
`-arch=native` needs CUDA 11.5+; otherwise use the card's compute capability (`-arch=sm_80` for A100, `sm_90` for H100).
The 21 images (`cuda/data/real`, 1.1 GB, not in git) must be copied to the server or rebuilt with
`cuda/tools/prepare_real_images.py` (sources in `cuda/REAL_IMAGES.md`). Then copy the new
`cuda/results/paper_format/<MACHINE>/` folder back and rerun `paper_charts.py`: each machine becomes a group on the
Fig. 12 x-axis, as the paper's Desktop / Server groups.

## Reading the charts honestly

- Our 16-bit images are real 16-bit data (CT, MRI, Sentinel-2, native 16-bit photos); the paper's were 8-bit RGB
  photos converted to 16-bit luminance. Different images, different GPU: compare ratios, not absolute MPix/s.
- The 8-bit bars are the authors' kernels on the same image shifted to 8 bits (f >> 8). On CT, MRI and Sentinel-2 that
  leaves only 1-61 grey levels, so those 8-bit bars are inflated; on the MRI mosaic with its true 247 levels the gap
  between our best 16-bit and the authors' best 8-bit kernel was 1.12x (2026-10-14).
- Our timed window includes the whole input copy. Since 2026-11-10 the best variant overlaps the copy with its tile
  kernel (bands on two streams), as the authors hide part of theirs behind computation.
- Table 2 for the best variant: with the overlap, "copy-in" is the first band only and "local trees" contains the
  rest of the copy.
- No CPU (Salembier) bars yet: the authors' CPU code needs Linux; it can be added from a server run.
