# Generality study: speed-up of the final method by image family and tree shape

Final method `TILE32 pk 1df j sk ov`; speed-up = authors' kernel time / ours (median of 10 runs, input copy included).
Every row is exact (0 mismatches against the CPU reference).

## Images per family

| family | original 21 | new | total |
|---|---:|---:|---:|
| photo | 15 | 0 | 15 |
| medical | 4 | 8 | 12 |
| satellite | 2 | 6 | 8 |
| astronomy | 0 | 5 | 5 |
| elevation | 0 | 5 | 5 |
| microscopy | 0 | 6 | 6 |
| synthetic | 0 | 11 | 11 |
| **all** | 21 | 41 | 62 |

## Speed-up vs the authors' 16-bit BASE: geometric mean (worst image) per family and GPU

| family | Desktop-RTX5060 | A4500 | A5000 | A6000 | RTX3090 | A100 | A6000-slowcopy |
|---|---:|---:|---:|---:|---:|---:|---:|
| photo | 4.15x (2.80) | 3.09x (2.05) | 3.32x (2.07) | 3.01x (1.87) | 3.16x (1.97) | 2.91x (1.16) | - |
| medical | 2.13x (1.53) | 1.56x (1.37) | 1.97x (1.44) | 1.88x (1.44) | 1.94x (1.38) | 1.71x (1.44) | 1.49x (1.07) |
| satellite | 3.29x (2.83) | 1.35x (1.24) | 2.42x (2.30) | 2.13x (1.86) | 2.21x (2.06) | 1.86x (1.68) | 1.52x (1.09) |
| astronomy | 2.84x (2.52) | - | 2.92x (2.39) | 2.67x (2.19) | 2.86x (2.39) | 2.26x (1.50) | 1.87x (1.63) |
| elevation | 2.54x (2.22) | - | 2.19x (1.53) | 1.86x (1.27) | 1.92x (1.14) | 1.79x (1.26) | 1.28x (1.16) |
| microscopy | 1.80x (1.51) | - | 1.88x (1.67) | 1.76x (1.64) | 1.86x (1.71) | 1.63x (1.33) | 1.24x (1.12) |
| synthetic | 3.69x (1.68) | - | 2.78x (0.85) | 2.51x (0.65) | 2.70x (0.89) | 2.01x (0.56) | 1.95x (0.65) |
| **all** | 2.98x (1.51) | 2.51x (1.24) | 2.53x (0.85) | 2.30x (0.65) | 2.42x (0.89) | 2.07x (0.56) | 1.58x (0.65) |
| images | 62 | 21 | 62 | 62 | 62 | 62 | 41 |

## Speed-up vs the authors' best 16-bit kernel: geometric mean (worst image) per family and GPU

| family | Desktop-RTX5060 | A4500 | A5000 | A6000 | RTX3090 | A100 | A6000-slowcopy |
|---|---:|---:|---:|---:|---:|---:|---:|
| photo | 3.81x (2.57) | 2.72x (1.73) | 3.05x (1.90) | 2.49x (1.45) | 2.50x (1.56) | 2.59x (1.16) | - |
| medical | 2.12x (1.53) | 1.54x (1.31) | 1.92x (1.44) | 1.87x (1.44) | 1.88x (1.38) | 1.63x (1.29) | 1.48x (1.07) |
| satellite | 3.11x (2.53) | 1.32x (1.20) | 2.35x (2.22) | 2.05x (1.81) | 2.13x (2.02) | 1.84x (1.67) | 1.46x (1.07) |
| astronomy | 2.73x (2.51) | - | 2.64x (2.21) | 2.55x (2.14) | 2.53x (2.13) | 1.92x (1.27) | 1.83x (1.63) |
| elevation | 2.50x (2.22) | - | 2.13x (1.53) | 1.83x (1.27) | 1.78x (1.14) | 1.67x (1.26) | 1.26x (1.14) |
| microscopy | 1.80x (1.51) | - | 1.83x (1.67) | 1.73x (1.64) | 1.78x (1.69) | 1.56x (1.21) | 1.22x (1.08) |
| synthetic | 3.28x (1.68) | - | 2.42x (0.77) | 2.22x (0.63) | 2.42x (0.87) | 1.80x (0.55) | 1.74x (0.65) |
| **all** | 2.82x (1.51) | 2.28x (1.20) | 2.37x (0.77) | 2.12x (0.63) | 2.17x (0.87) | 1.91x (0.55) | 1.51x (0.65) |
| images | 62 | 21 | 62 | 62 | 62 | 62 | 41 |

## New images only (41 images, 6 families): speed-up vs BASE, geometric mean (worst image)

| family | Desktop-RTX5060 | A5000 | A6000 | RTX3090 | A100 | A6000-slowcopy |
|---|---:|---:|---:|---:|---:|---:|
| medical | 2.20x (1.53) | 2.02x (1.53) | 1.94x (1.69) | 2.03x (1.56) | 1.76x (1.44) | 1.49x (1.07) |
| satellite | 3.17x (2.83) | 2.44x (2.30) | 2.20x (1.98) | 2.24x (2.17) | 1.86x (1.68) | 1.52x (1.09) |
| astronomy | 2.84x (2.52) | 2.92x (2.39) | 2.67x (2.19) | 2.86x (2.39) | 2.26x (1.50) | 1.87x (1.63) |
| elevation | 2.54x (2.22) | 2.19x (1.53) | 1.86x (1.27) | 1.92x (1.14) | 1.79x (1.26) | 1.28x (1.16) |
| microscopy | 1.80x (1.51) | 1.88x (1.67) | 1.76x (1.64) | 1.86x (1.71) | 1.63x (1.33) | 1.24x (1.12) |
| synthetic | 3.69x (1.68) | 2.78x (0.85) | 2.51x (0.65) | 2.70x (0.89) | 2.01x (0.56) | 1.95x (0.65) |
| **all new** | 2.72x (1.51) | 2.37x (0.85) | 2.16x (0.65) | 2.27x (0.89) | 1.88x (0.56) | 1.58x (0.65) |

Images where the final method is slower than BASE: 8 of 372 image x GPU rows.
                 gpu                   image  vs_base
          JRCAI-A100            syn_ramp.pgm 0.559161
         JRCAI-A5000            syn_ramp.pgm 0.846859
JRCAI-A6000-slowcopy        syn_plateaus.pgm 0.953652
JRCAI-A6000-slowcopy            syn_ramp.pgm 0.650596
JRCAI-A6000-slowcopy syn_spectral_b10_q8.pgm 0.958161
JRCAI-A6000-slowcopy      syn_star_field.pgm 0.925099
         JRCAI-A6000            syn_ramp.pgm 0.649974
       JRCAI-RTX3090            syn_ramp.pgm 0.893230

## Does every step help on every family? (geomean over GPUs and images, speed-up vs BASE after each step)

| family | tiles+record+column | + jumps | + skeleton | + overlap |
|---|---:|---:|---:|---:|
| photo | 1.81x | 2.31x | 3.04x | 3.25x |
| medical | 1.63x | 1.56x | 1.65x | 1.84x |
| satellite | 1.23x | 1.44x | 1.69x | 2.16x |
| astronomy | 1.53x | 1.51x | 1.98x | 2.54x |
| elevation | 1.36x | 1.34x | 1.64x | 1.89x |
| microscopy | 1.61x | 1.55x | 1.58x | 1.68x |
| synthetic | 1.35x | 1.80x | 2.01x | 2.55x |

## Speed-up vs tree shape: Spearman rank correlation (per GPU, all images)

| descriptor | Desktop-RTX5060 | A4500 | A5000 | A6000 | RTX3090 | A100 | A6000-slowcopy |
|---|---:|---:|---:|---:|---:|---:|---:|
| nodes_per_px | +0.40 | +0.60 | +0.44 | +0.51 | +0.41 | +0.44 | +0.44 |
| leaf_share | -0.38 | -0.49 | -0.23 | -0.17 | -0.18 | -0.02 | -0.02 |
| depth_mean | +0.57 | +0.56 | +0.49 | +0.50 | +0.45 | +0.31 | +0.43 |
| chain_share | +0.07 | -0.04 | -0.04 | -0.07 | -0.03 | +0.01 | -0.05 |
| span_share | -0.34 | -0.59 | -0.44 | -0.51 | -0.41 | -0.46 | -0.43 |
| flat_edges | -0.20 | -0.39 | -0.15 | -0.24 | -0.10 | -0.12 | -0.26 |
| flat_tiles | +0.14 | -0.19 | +0.07 | -0.01 | +0.10 | -0.00 | -0.21 |
| levels | +0.60 | +0.63 | +0.55 | +0.52 | +0.51 | +0.39 | +0.30 |
| pixels | +0.29 | +0.06 | +0.19 | +0.09 | +0.14 | -0.10 | -0.10 |

## Range of tree shapes covered: original 21 images vs all images

| descriptor | original 21: min - max | all images: min - max | lowest | highest |
|---|---|---|---|---|
| nodes_per_px | 0.0731 - 0.553 | 0.000178 - 0.601 | syn_plateaus | syn_white_noise |
| leaf_share | 0.0787 - 0.486 | 0.000122 - 0.774 | syn_ramp | micro_gowt1_frame |
| depth_mean | 33 - 2.82e+04 | 1.26 - 3.32e+04 | micro_gowt1_frame | syn_spectral_b20 |
| chain_share | 0.134 - 0.891 | 0.134 - 1 | mr_head_mosaic8x8 | syn_ramp |
| span_share | 0.465 - 0.93 | 0.402 - 1 | syn_white_noise | syn_plateaus |
| flat_edges | 2.7e-05 - 0.846 | 0 - 0.983 | syn_ramp | syn_plateaus |
| flat_tiles | 0 - 0.844 | 0 - 0.844 | astro_carina_nebula | s2_alps_b8a |
| levels | 166 - 6.55e+04 | 108 - 6.55e+04 | micro_gowt1_frame | syn_white_noise |
| pixels | 6.55e+04 - 3.91e+07 | 6.55e+04 - 3.91e+07 | mr_brain_tumor_slice | photo16_big_building |

Figures: `docs/figures/generality/` (fig_families.png, fig_tree_shape.png). Per-image numbers: `cuda/results/generality/per_image.csv`.
