# Cross-hardware figures beyond the paper's chart types

Made by `cuda/tools/hw_report_figs.py` from `cuda/results/paper_format/` (six machines), the diagnostic link counts and the 2026-11-10 bit-depth sweep.

| file | what |
|---|---|
| [E1_steps_per_gpu.png](E1_steps_per_gpu.png) | Each step of the method on each GPU (kernel time, geometric mean over 21 images). Every step adds on every GPU. |
| [E2_throughput_vs_hardware.png](E2_throughput_vs_hardware.png) | Throughput on each GPU. Ours stays near 1.1 GPix/s on five of six GPUs (the A4500 is held back by its node's slow copy); the authors' 16-bit Base and 8-bit kernel gain from wider GPUs. |
| [E3_per_image_heatmap.png](E3_per_image_heatmap.png) | Speed-up of our best over the fastest of the authors' three 16-bit variants (Base, Halo, Base+grid), per image and GPU. Every cell is above 1. |
| [E4_designB_vs_best.png](E4_designB_vs_best.png) | Time of our best divided by Design B's time, per image and GPU (> 1 = coarse-to-fine faster). On the big Ampere GPUs Design B wins most photos; 'oracle' = gain of a perfect per-image choice. |
| [E5_phases_per_gpu.png](E5_phases_per_gpu.png) | Where our best spends its time on each GPU (paper Table 2, across hardware). The A100's merge is inflated by the spider web; the A4500's tile phase by its slow copy. |
| [E6_zip_lengths_A100.png](E6_zip_lengths_A100.png) | Share of the border merge's link attempts by zip length (diagnostic build). With the skeleton the A4500 has no zip above 4,094 attempts; the A100 keeps zips of 16,383-32,766. |
| [E7_check_vs_paper_8bit.png](E7_check_vs_paper_8bit.png) | Consistency check: the authors' own 8-bit kernels. Left: the numbers printed in their Fig. 12 (24 MPix satellite image, their GPUs). Right: our runs of the same kernels on our GPUs (two 30 MPix Sentinel-2 scenes, f >> 8). Same order of magnitude; newer GPUs at or above their servers. |
| [E8_bitdepth_sweep.png](E8_bitdepth_sweep.png) | Cost of extra bits on the 15 photos (RTX 5060, 2026-11-10 run): the authors' 16-bit Base grows 7.6x from 8 to 16 bits, ours 3.5x. |
