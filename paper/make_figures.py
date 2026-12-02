"""Figures of the final article that are new since the progress report, and every number the article quotes from
the cross-hardware runs. The RTX 5060 figures (fig_bitdepth, fig_progress, fig_images) come from
paper/make_figures_rtx5060.py (protocol run of 2026-11-10).

    python paper/make_figures.py      # from the repository root

Inputs: cuda/results/paper_format/<MACHINE>/raw.csv (paper protocol: 10 runs, 21 images, 11 variants, all exact)
        cuda/results/paper_format/JRCAI-{A4500,A100}/linkstats.txt (diagnostic build, link attempts per zip)
"""
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, INK, INK2, GRID = "#a3a29c", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False,
})
R = os.path.join(ROOT, "cuda/results/paper_format")
HW = [("RTX 5060", "Desktop-RTX5060", 30, 2512), ("A4500", "JRCAI-A4500", 56, 1650), ("A5000", "JRCAI-A5000", 64, 1695),
      ("RTX 3090", "JRCAI-RTX3090", 82, 1695), ("A6000", "JRCAI-A6000", 84, 1800), ("A100", "JRCAI-A100", 108, 1410)]
BEST = "TILE32 pk 1df j sk ov"
AUTH16 = ["CUDA_BASE_HDR", "CUDA_HALO_HDR", "CUDA_BASE_HDR+grid"]
AUTH8 = ["CUDA_BASE", "CUDA_OPTIM_1D", "CUDA_OPTIM_1D+grid"]
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))
cls = lambda im: "Medical" if im.startswith(("ct_", "mr_")) else "Satellite" if im.startswith("s2_") else "Photo"

D, K, W, E = {}, {}, {}, {}
for name, folder, _, _ in HW:
    d = pd.read_csv(os.path.join(R, folder, "raw.csv"))
    assert (d.mismatches == 0).all() and len(d) == 231, folder
    d["mpix"] = d.width * d.height / 1e6
    D[name] = d
    K[name] = d[d.bits == 16].pivot_table(index="image", columns="variant", values="kernel_ms_median")
    W[name] = d[d.bits == 16].pivot_table(index="image", columns="variant", values="wall_ms_median")
    E[name] = d[d.bits == 8].pivot_table(index="image", columns="variant", values="kernel_ms_median")

# ----------------------------------------------------------------------------------------- numbers for the text
print("== cross-hardware, best variant (kernel time incl. input copy, median of 10 runs, geomean over 21 images)")
steps = [("TILE32 pk 1df", "(c)"), ("TILE32 pk 1df j", "(d)"), ("TILE32 pk 1df j sk", "(e)"), (BEST, "(f)"), ("C2F sq pk", "B")]
for name, *_ in HW:
    k, w, e = K[name], W[name], E[name]
    s = k["CUDA_BASE_HDR"] / k[BEST]
    sb = k[AUTH16].min(axis=1) / k[BEST]
    tp = gm(D[name][(D[name].bits == 16) & (D[name].variant == BEST)].kernel_mpix_s)
    tb = gm(D[name][(D[name].bits == 16) & (D[name].variant == "CUDA_BASE_HDR")].kernel_mpix_s)
    orc = gm(k[BEST] / np.minimum(k[BEST], k["C2F sq pk"]))
    st = " ".join("%s %.2f" % (lab, gm(k["CUDA_BASE_HDR"] / k[v])) for v, lab in steps)
    print("%-8s vs Base %.2fx (worst %.2fx %s) vs best %.2fx; wall %.2fx; ours %4.0f / Base %3.0f MPix/s; "
          "16b/8b authors %.2f ours %.2f; B wins %2d, oracle +%.0f%% | %s" % (
              name, gm(s), s.min(), s.idxmin(), gm(sb), gm(w["CUDA_BASE_HDR"] / w[BEST]), tp, tb,
              gm(k["CUDA_BASE_HDR"] / e["CUDA_BASE"]), gm(k[BEST] / e["CUDA_BASE"]),
              int((k["C2F sq pk"] < k[BEST]).sum()), 100 * (orc - 1), st))
    for c in ("Medical", "Satellite", "Photo"):
        ims = [i for i in k.index if cls(i) == c]
        print("           %-9s %.2fx" % (c, gm(s[ims])))
print("spider web, best, border phase ms:", {n: round(float(D[n][(D[n].bits == 16) & (D[n].variant == BEST) &
                                                                  (D[n].image == "photo16_spider_web.pgm")].phase_border_ms.iloc[0]), 1) for n, *_ in HW})

# ----------------------------------------------------------------------------------------- Fig.: cross-hardware
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.15), gridspec_kw={"width_ratios": [1.45, 1]})
labs = [("TILE32 pk 1df", "(c) Design A", "#c9d9ee"), ("TILE32 pk 1df j", "(d) + jumps", "#8fb3e2"),
        ("TILE32 pk 1df j sk", "(e) + skeleton", "#4f8fd9"), (BEST, "(f) + overlap = best", BLUE),
        ("C2F sq pk", "Design B", ORANGE)]
w_ = 0.15
for kk, (v, lab, col) in enumerate(labs):
    ys = [gm(K[n]["CUDA_BASE_HDR"] / K[n][v]) for n, *_ in HW]
    xs = [j + (kk - 2) * w_ for j in range(len(HW))]
    a1.bar(xs, ys, w_ * 0.92, color=col, label=lab, zorder=2)
    if v == BEST:
        for x, y in zip(xs, ys):
            a1.text(x, y + 0.07, "%.2f" % y, ha="center", va="bottom", fontsize=5.8, rotation=90)
a1.axhline(1, color=INK2, lw=0.6, ls=(0, (3, 2)))
a1.set_xticks(range(len(HW)))
a1.set_xticklabels(["%s\n%d SMs" % (n, sm) for n, _, sm, _ in HW])
a1.set_ylabel("Speed-up over the authors'\n16-bit Base (geomean)")
a1.set_ylim(0, 4.2)
a1.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
a1.legend(ncol=3, loc="upper right", fontsize=6, handlelength=1.2, columnspacing=0.8)
a1.set_title("(a) Each step on each GPU", fontsize=7.5, loc="left")
best = [gm(D[n][(D[n].bits == 16) & (D[n].variant == BEST)].kernel_mpix_s) for n, *_ in HW]
base = [gm(D[n][(D[n].bits == 16) & (D[n].variant == "CUDA_BASE_HDR")].kernel_mpix_s) for n, *_ in HW]
x = np.arange(len(HW))
a2.bar(x - 0.19, base, 0.36, color=GREY, label="authors' 16-bit Base", zorder=2)
a2.bar(x + 0.19, best, 0.36, color=BLUE, label="ours (best)", zorder=2)
for xx, y in zip(x + 0.19, best):
    a2.text(xx, y + 25, "%.0f" % y, ha="center", va="bottom", fontsize=5.8, rotation=90)
for xx, y in zip(x - 0.19, base):
    a2.text(xx, y + 25, "%.0f" % y, ha="center", va="bottom", fontsize=5.8, rotation=90)
a2.set_xticks(x)
a2.set_xticklabels([n for n, *_ in HW], rotation=30, ha="right")
a2.set_ylabel("Throughput, MPix/s (geomean)")
a2.set_ylim(0, 1850)
a2.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
a2.legend(loc="upper left", fontsize=6, ncol=2)
a2.set_title("(b) Throughput against hardware", fontsize=7.5, loc="left")
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT, "fig_hardware.pdf"))
plt.close(fig)


# ----------------------------------------------------------------------------------------- Fig.: zip lengths
def zip_hist(path, variant):
    txt = open(path).read()
    blk = txt.split("== photo16_spider_web / %s\n" % variant)[1].split("== ")[0]
    line = [l for l in blk.splitlines() if "k=0:" in l][0]
    return [(int(k), float(m)) for k, _, m in re.findall(r"k=(\d+): ([\d.]+)% / ([\d.]+)%", line)]


fig, ax = plt.subplots(figsize=(3.4, 1.75))
for kk, (lab, folder, col) in enumerate([("A4500 (56 SMs)", "JRCAI-A4500", GREY), ("A100 (108 SMs)", "JRCAI-A100", ORANGE)]):
    h = zip_hist(os.path.join(R, folder, "linkstats.txt"), BEST)
    ax.bar([b + (kk - 0.5) * 0.4 for b, _ in h], [m for _, m in h], 0.38, color=col, label=lab, zorder=2)
ax.set_yscale("log")
ax.set_xticks(range(0, 15, 2))
ax.set_xticklabels(["%d" % (2 ** b - 1) for b in range(0, 15, 2)])
ax.set_xlabel("Link attempts per border zip (bin start, powers of two)")
ax.set_ylabel("Share of attempts (%)")
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
ax.legend(loc="upper right")
fig.savefig(os.path.join(OUT, "fig_zips.pdf"))
plt.close(fig)
print("figures written to", OUT)
