"""Extra cross-hardware figures for the results report (beyond the paper's chart types), in the paper's look.

    python cuda/tools/hw_report_figs.py            # -> docs/figures/hardware_report/*.png + index.md

Reads cuda/results/paper_format/<MACHINE>/raw.csv (paper_protocol.sh runs), the paper's numbers
(paper_format/paper_reference.csv), the diagnostic link counts (paper_format/JRCAI-*/linkstats.txt) and the
2026-11-10 bit-depth sweep. Every value is computed from these files.
"""
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = "cuda/results/paper_format"
OUT = "docs/figures/hardware_report"
os.makedirs(OUT, exist_ok=True)
DEEP = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#CCCCCC",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E5E5E5", "axes.axisbelow": True,
                     "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "legend.frameon": False,
                     "savefig.dpi": 170, "savefig.bbox": "tight"})
# desktop first, then workstation / consumer Ampere by SM count, server last (the paper's Desktop -> Server order)
HW = [("RTX 5060", "Desktop-RTX5060", 30, 2512), ("RTX A4500", "JRCAI-A4500", 56, 1650),
      ("RTX A5000", "JRCAI-A5000", 64, 1695), ("RTX 3090", "JRCAI-RTX3090", 82, 1695),
      ("RTX A6000", "JRCAI-A6000", 84, 1800), ("A100", "JRCAI-A100", 108, 1410)]
BEST = "TILE32 pk 1df j sk ov"
AUTH = ["CUDA_BASE_HDR", "CUDA_HALO_HDR", "CUDA_BASE_HDR+grid"]
STEPS = [("(c) Design A", "TILE32 pk 1df"), ("(d) + jumps", "TILE32 pk 1df j"), ("(e) + skeleton", "TILE32 pk 1df j sk"),
         ("(f) + overlap (best)", BEST), ("Design B (coarse-to-fine)", "C2F sq pk")]
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))
short = lambda im: (im.replace(".pgm", "").replace("photo16_", "").replace("_mosaic8x8", " mosaic").replace("_b8a", "")
                    .replace("_iso_", " ISO ").replace("_", " "))
cls = lambda im: "medical" if im.startswith(("ct_", "mr_")) else "satellite" if im.startswith("s2_") else "photo"


def load(folder):
    d = pd.read_csv(f"{R}/{folder}/raw.csv")
    assert (d.mismatches == 0).all(), folder
    d["mpix"] = d.width * d.height / 1e6
    return d


D = {name: load(f) for name, f, _, _ in HW}
K = {n: d[d.bits == 16].pivot_table(index="image", columns="variant", values="kernel_ms_median") for n, d in D.items()}
IMAGES = sorted(K["RTX 5060"].index, key=lambda im: ({"medical": 0, "satellite": 1, "photo": 2}[cls(im)], im))
made = []


def save(fig, name, what):
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    made.append((name, what))


# E1 steps per GPU
fig, ax = plt.subplots(figsize=(10, 3.6))
w = 0.16
for k, (lab, v) in enumerate(STEPS):
    ys = [gm(K[n]["CUDA_BASE_HDR"] / K[n][v]) for n, *_ in HW]
    xs = [j + (k - 2) * w for j in range(len(HW))]
    ax.bar(xs, ys, w * 0.95, color=DEEP[[5, 6, 7, 3, 4][k]], label=lab)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.04, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
ax.axhline(1, color="black", ls="--", lw=1)
ax.set_xticks(range(len(HW)))
ax.set_xticklabels([f"{n}\n{sm} SMs, {mhz} MHz" for n, _, sm, mhz in HW])
ax.set_ylabel("speed-up over the authors'\n16-bit Base (geomean, 21 images)")
ax.set_ylim(0, 4.3)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save(fig, "E1_steps_per_gpu", "Each step of the method on each GPU (kernel time, geometric mean over 21 images). Every step adds on every GPU.")

# E2 throughput vs hardware: best and the authors' Base
fig, ax = plt.subplots(figsize=(10, 3.4))
best = [gm(D[n][(D[n].bits == 16) & (D[n].variant == BEST)].kernel_mpix_s) for n, *_ in HW]
base = [gm(D[n][(D[n].bits == 16) & (D[n].variant == "CUDA_BASE_HDR")].kernel_mpix_s) for n, *_ in HW]
b8 = [gm(D[n][(D[n].bits == 8) & (D[n].variant == "CUDA_OPTIM_1D")].kernel_mpix_s) for n, *_ in HW]
x = np.arange(len(HW))
for k, (ys, lab, c) in enumerate([(base, "Authors' Base 16-bit", DEEP[2]), (best, "Ours, best 16-bit", DEEP[7]),
                                   (b8, "Authors' 1D-optimized 8-bit (f >> 8, reference)", DEEP[1])]):
    ax.bar(x + (k - 1) * 0.27, ys, 0.26, color=c, label=lab)
    for xx, y in zip(x + (k - 1) * 0.27, ys):
        ax.text(xx, y * 1.02, f"{y / 1000:.2f}G" if y >= 1000 else f"{y:.0f}M", ha="center", va="bottom", fontsize=7, rotation=45)
ax.set_yscale("log")
ax.set_ylim(150, 30000)
ax.set_xticks(x)
ax.set_xticklabels([f"{n}\n{sm} SMs, {mhz} MHz" for n, _, sm, mhz in HW])
ax.set_ylabel("throughput, MPix/s (log)\ngeomean over 21 images")
ax.legend(ncol=3, loc="upper left")
save(fig, "E2_throughput_vs_hardware", "Throughput on each GPU. Ours stays near 1.1 GPix/s on five of six GPUs (the A4500 is held back by its node's slow copy); the authors' 16-bit Base and 8-bit kernel gain from wider GPUs.")

# E3 per-image speed-up over the authors' best variant: heatmap images x GPUs
M = np.array([[K[n].loc[im, AUTH].min() / K[n].loc[im, BEST] for n, *_ in HW] for im in IMAGES])
fig, ax = plt.subplots(figsize=(7.4, 8.2))
im_ = ax.imshow(M, cmap="Blues", vmin=1, vmax=7, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 4.2 else "black")
ax.set_xticks(range(len(HW)))
ax.set_xticklabels([n for n, *_ in HW], rotation=30, ha="right")
ax.set_yticks(range(len(IMAGES)))
ax.set_yticklabels([f"{short(i)} ({cls(i)[:3]})" for i in IMAGES])
ax.grid(False)
fig.colorbar(im_, ax=ax, shrink=0.6, label="speed-up over the authors' best 16-bit variant")
save(fig, "E3_per_image_heatmap", "Speed-up of our best over the fastest of the authors' three 16-bit variants (Base, Halo, Base+grid), per image and GPU. Every cell is above 1.")

# E4 Design B / best per image: where coarse-to-fine wins
M2 = np.array([[K[n].loc[im, BEST] / K[n].loc[im, "C2F sq pk"] for n, *_ in HW] for im in IMAGES])
fig, ax = plt.subplots(figsize=(7.4, 8.2))
im_ = ax.imshow(np.log2(M2), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
for i in range(M2.shape[0]):
    for j in range(M2.shape[1]):
        ax.text(j, i, f"{M2[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
ax.set_xticks(range(len(HW)))
ax.set_xticklabels([f"{n}\noracle +{(gm(np.maximum(M2[:, j], 1)) - 1) * 100:.0f}%" for j, (n, *_) in enumerate(HW)], rotation=0, fontsize=7.5)
ax.set_yticks(range(len(IMAGES)))
ax.set_yticklabels([f"{short(i)} ({cls(i)[:3]})" for i in IMAGES])
ax.grid(False)
fig.colorbar(im_, ax=ax, shrink=0.6, label="log2(time of best / time of Design B): red = Design B faster")
save(fig, "E4_designB_vs_best", "Time of our best divided by Design B's time, per image and GPU (> 1 = coarse-to-fine faster). On the big Ampere GPUs Design B wins most photos; 'oracle' = gain of a perfect per-image choice.")

# E5 phases of the best per GPU (Table 2 across hardware), sum over 21 images
fig, ax = plt.subplots(figsize=(10, 3.2))
ph = ["phase_copy_ms", "phase_tile_ms", "phase_border_ms", "phase_flatten_ms"]
labels = ["copy in (overlapped)", "local trees (tiles)", "merge global (borders)", "flatten"]
left = np.zeros(len(HW))
for k, p in enumerate(ph):
    vals = np.array([D[n][(D[n].bits == 16) & (D[n].variant == BEST)][p].sum() for n, *_ in HW])
    ax.barh(range(len(HW)), vals, left=left, color=DEEP[[7, 0, 3, 4][k]], label=labels[k])
    for j, (l_, v) in enumerate(zip(left, vals)):
        if v > 12:
            ax.text(l_ + v / 2, j, f"{v:.0f}", ha="center", va="center", color="white", fontsize=8)
    left += vals
for j, t in enumerate(left):
    ax.text(t + 3, j, f"{t:.0f} ms", va="center", fontsize=8)
ax.set_yticks(range(len(HW)))
ax.set_yticklabels([n for n, *_ in HW])
ax.invert_yaxis()
ax.set_xlabel("kernel time of our best, summed over the 21 images (ms, phases of the last timed call)")
ax.grid(axis="x", color="#E5E5E5")
ax.grid(axis="y", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
save(fig, "E5_phases_per_gpu", "Where our best spends its time on each GPU (paper Table 2, across hardware). The A100's merge is inflated by the spider web; the A4500's tile phase by its slow copy.")

# E6 zip lengths, spider web, best variant: A4500 vs A100 (diagnostic build)
def zip_hist(path, variant):
    txt = open(path).read()
    blk = txt.split(f"== photo16_spider_web / {variant}\n")[1].split("== ")[0]
    line = [l for l in blk.splitlines() if "k=0:" in l][0]
    return [(int(k), float(a), float(b)) for k, a, b in re.findall(r"k=(\d+): ([\d.]+)% / ([\d.]+)%", line)]


fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, var, title in [(axes[0], "TILE32 pk 1df j", "without skeleton (... j)"), (axes[1], BEST, "with skeleton (best)")]:
    for k, (gpu, folder) in enumerate([("RTX A4500 (56 SMs)", "JRCAI-A4500"), ("A100 (108 SMs)", "JRCAI-A100")]):
        h = zip_hist(f"{R}/{folder}/linkstats.txt", var)
        ax.bar([b + (k - 0.5) * 0.4 for b, _, _ in h], [m for _, _, m in h], 0.38, color=DEEP[[0, 3][k]], label=gpu)
    ax.set_xticks(range(0, 15, 2))
    ax.set_xticklabels([f"{2 ** b - 1}" for b in range(0, 15, 2)], rotation=45)
    ax.set_xlabel("link attempts per zip (bin start)")
    ax.set_title("spider web, " + title)
    ax.set_yscale("log")
axes[0].set_ylabel("share of all link attempts (%)")
axes[1].legend()
save(fig, "E6_zip_lengths_A100", "Share of the border merge's link attempts by zip length (diagnostic build). With the skeleton the A4500 has no zip above 4,094 attempts; the A100 keeps zips of 16,383-32,766.")

# E7 the authors' own 8-bit kernels: their Fig. 12 numbers next to our runs (satellite class)
ref = pd.read_csv(f"{R}/paper_reference.csv", comment="#")
ref = ref[(ref.table_or_figure == "fig12") & (ref.image == "Satellite") & (ref.mode != "cpu")]
rows = []
for hwname in ["Desktop 1", "Desktop 2", "Server 1", "Server 2"]:
    r = ref[ref.hardware == hwname]
    get = lambda alg, mode: float(r[(r.algorithm == alg) & (r["mode"] == mode)].mpix_s.iloc[0])
    rows.append((f"{r.gpu.iloc[0]}\n(paper)", get("Base", "with_transfers"), get("1D-optimized", "with_transfers"),
                 get("Base", "kernel"), get("1D-optimized", "kernel")))
for n, *_ in HW:
    d = D[n][(D[n].bits == 8) & D[n].image.str.startswith("s2_")]
    t = lambda v, col: gm(d[d.variant == v].mpix / (d[d.variant == v][col] / 1e3))
    rows.append((f"{n}\n(ours)", t("CUDA_BASE", "wall_ms_median"), t("CUDA_OPTIM_1D", "wall_ms_median"),
                 t("CUDA_BASE", "kernel_ms_median"), t("CUDA_OPTIM_1D", "kernel_ms_median")))
fig, ax = plt.subplots(figsize=(11, 3.6))
names = ["Base (with mem. transfers)", "1D-optimized (with mem. transfers)", "Base (kernels only)", "1D-optimized (kernels only)"]
for k in range(4):
    xs = [j + (k - 1.5) * 0.2 for j in range(len(rows))]
    ys = [r[k + 1] / 1000 for r in rows]
    ax.bar(xs, ys, 0.19, color=DEEP[[2, 3, 4, 5][k]], label=names[k])
    for xx, y in zip(xs, ys):
        ax.text(xx, y + 0.1, f"{y:.1f}G" if y >= 1 else f"{y * 1000:.0f}M", ha="center", va="bottom", fontsize=6.5, rotation=60)
ax.axvline(3.5, color="#999999", ls=":")
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
ax.set_ylabel("GPix/s")
ax.set_ylim(0, max(max(r[1:]) for r in rows) / 1000 * 1.3)
ax.legend(ncol=2, loc="upper left", title="The authors' 8-bit kernels")
save(fig, "E7_check_vs_paper_8bit", "Consistency check: the authors' own 8-bit kernels. Left: the numbers printed in their Fig. 12 (24 MPix satellite image, their GPUs). Right: our runs of the same kernels on our GPUs (two 30 MPix Sentinel-2 scenes, f >> 8). Same order of magnitude; newer GPUs at or above their servers.")

# E8 bit-depth sweep (RTX 5060, 15 photos)
S = pd.read_csv("cuda/results/2026-11-10-bitdepth-sweep-raw.csv")
S = S[S.image.str.startswith("photo16_")]
bits = [8, 10, 12, 14, 16]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for k, (v, lab) in enumerate([("CUDA_BASE_HDR", "Authors' Base 16-bit"), (BEST, "Ours, best")]):
    ys = [S[S.variant == f"{v}@{b}"].kernel_ms_median.sum() for b in bits]
    ax.plot(bits, ys, "o-", color=[DEEP[2], DEEP[7]][k], lw=2, label=lab)
    for b, y in zip(bits, ys):
        ax.text(b, y * 1.06, f"{y:.0f}", ha="center", fontsize=7.5)
a8 = S[S.variant.isin(["CUDA_BASE", "CUDA_OPTIM_1D", "CUDA_OPTIM_1D+grid"])].pivot_table(index="image", columns="variant", values="kernel_ms_median").min(axis=1).sum()
ax.axhline(a8, color=DEEP[1], ls="--", lw=1.2, label=f"Authors' best 8-bit on f >> 8 ({a8:.0f} ms)")
ax.set_xticks(bits)
ax.set_xlabel("bits per pixel (image shifted to b bits)")
ax.set_ylabel("kernel time, 15 photos (ms)")
ax.legend()
save(fig, "E8_bitdepth_sweep", "Cost of extra bits on the 15 photos (RTX 5060, 2026-11-10 run): the authors' 16-bit Base grows 7.6x from 8 to 16 bits, ours 3.5x.")

with open(f"{OUT}/index.md", "w") as f:
    f.write("# Cross-hardware figures beyond the paper's chart types\n\nMade by `cuda/tools/hw_report_figs.py` from "
            "`cuda/results/paper_format/` (six machines), the diagnostic link counts and the 2026-11-10 bit-depth sweep.\n\n")
    f.write("| file | what |\n|---|---|\n")
    for n, w_ in made:
        f.write(f"| [{n}.png]({n}.png) | {w_} |\n")
print("\n".join(n for n, _ in made))
