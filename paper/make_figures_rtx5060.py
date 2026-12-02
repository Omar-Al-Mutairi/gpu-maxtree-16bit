"""RTX 5060 figures of the article (fig_progress, fig_images, fig_bitdepth) and the numbers quoted with them.

    python paper/make_figures_rtx5060.py      # from the repository root

Inputs (all measured on the RTX 5060, every row exact against the CPU reference):
  cuda/results/paper_format/Desktop-RTX5060/raw.csv   paper protocol, 21 images x 11 variants, 10 runs (2026-11-10)
  cuda/results/2026-11-14-progression-raw.csv         TILE32 and TILE32 pk, same protocol (2026-11-14)
  cuda/results/2026-11-10-bitdepth-sweep-raw.csv      the same images at 8-16 bits (2026-11-10)
Outputs: figures/fig_progress.pdf, figures/fig_images.pdf, figures/fig_bitdepth.pdf, and the numbers quoted in the text
(printed).
"""
import collections
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# validated reference palette (dataviz skill), light mode; grey = the authors' baselines
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, INK, INK2, GRID = "#a3a29c", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = 3.5  # IEEE column width, inches


def gm(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def load(path):
    t = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        assert r["mismatches"] in ("0", ""), (path, r["image"], r["variant"])
        t[r["image"].replace(".pgm", "")][(r["variant"], int(r["bits"]))] = r
    return t


P = load(os.path.join(ROOT, "cuda/results/paper_format/Desktop-RTX5060/raw.csv"))
G = load(os.path.join(ROOT, "cuda/results/2026-11-14-progression-raw.csv"))
S = load(os.path.join(ROOT, "cuda/results/2026-11-10-bitdepth-sweep-raw.csv"))
IMAGES = sorted(P)
for im in IMAGES:
    P[im].update(G[im])
K = lambda im, v, b=16: float(P[im][(v, b)]["kernel_ms_median"])
MP = {im: int(P[im][("CUDA_BASE_HDR", 16)]["width"]) * int(P[im][("CUDA_BASE_HDR", 16)]["height"]) / 1e6 for im in IMAGES}
CLASS = {im: "Medical" if im.startswith(("ct_", "mr_")) else "Satellite" if im.startswith("s2_") else "Photo" for im in IMAGES}
BASE = "CUDA_BASE_HDR"
AUTH16 = ("CUDA_BASE_HDR", "CUDA_HALO_HDR", "CUDA_BASE_HDR+grid")
AUTH8 = ("CUDA_BASE", "CUDA_OPTIM_1D", "CUDA_OPTIM_1D+grid")
BEST = "TILE32 pk 1df j sk ov"
abest = lambda im: min(K(im, v) for v in AUTH16)
a8best = lambda im: min(K(im, v, 8) for v in AUTH8)

# ------------------------------------------------------------------ numbers for the text
print("== results by class (kernel time incl. copy-in, median of 10 runs)")
for name, sel in (("Medical", lambda im: CLASS[im] == "Medical"), ("Satellite", lambda im: CLASS[im] == "Satellite"),
                  ("Photo", lambda im: CLASS[im] == "Photo"), ("All", lambda im: True)):
    ims = [im for im in IMAGES if sel(im)]
    sb = [K(im, BASE) / K(im, BEST) for im in ims]
    sa = [abest(im) / K(im, BEST) for im in ims]
    r8 = [K(im, BEST) / a8best(im) for im in ims]
    r8b = [K(im, BEST) / K(im, "CUDA_BASE", 8) for im in ims]
    rb8 = [K(im, BASE) / K(im, "CUDA_BASE", 8) for im in ims]
    tb = gm([MP[im] / K(im, BASE) * 1e3 for im in ims])
    to = gm([MP[im] / K(im, BEST) * 1e3 for im in ims])
    wall = gm([float(P[im][(BASE, 16)]["wall_ms_median"]) / float(P[im][(BEST, 16)]["wall_ms_median"]) for im in ims])
    print("%-9s n=%2d  MP %.0f  authors Base %5.0f MPix/s  ours %5.0f MPix/s  vs Base %.2fx (worst %.2fx)  vs authors best "
          "%.2fx (worst %.2fx)  ours/authors best 8-bit %.2f  ours/authors 8-bit Base %.2f  authors 16/8 Base %.2f  wall vs Base %.2fx"
          % (name, len(ims), sum(MP[im] for im in ims), tb, to, gm(sb), min(sb), gm(sa), min(sa), gm(r8), gm(r8b), gm(rb8), wall))

STEPS = [
    ("Authors' 16-bit Base", BASE),
    ("(a) square 32$\\times$32 tiles", "TILE32"),
    ("(b) + packed 64-bit record", "TILE32 pk"),
    ("(c) + column pre-pass, filter", "TILE32 pk 1df"),
    ("(d) + jump pointers", "TILE32 pk 1df j"),
    ("(e) + min-pooling skeleton", "TILE32 pk 1df j sk"),
    ("(f) + copy overlap (best)", BEST),
]
print("\n== progression (geomean speed-up vs authors' 16-bit Base, 21 images; worst image)")
prog = []
for label, v in STEPS:
    s = [K(im, BASE) / K(im, v) for im in IMAGES]
    w = min(range(len(IMAGES)), key=lambda i: s[i])
    prog.append((label, gm(s), s[w]))
    print("%-50s %.2fx  worst %.2fx (%s)" % (label.replace("$\\times$", "x"), gm(s), s[w], IMAGES[w]))
c2f = [K(im, BASE) / K(im, "C2F sq pk") for im in IMAGES]
ab = [K(im, BASE) / abest(im) for im in IMAGES]
print("Design B (C2F sq pk): %.2fx worst %.2fx; authors' best variant per image: %.2fx" % (gm(c2f), min(c2f), gm(ab)))
print("C2F faster than the best on: %s" % [im for im in IMAGES if K(im, "C2F sq pk") < K(im, BEST)])

# ------------------------------------------------------------------ Fig. 2: progression
fig, ax = plt.subplots(figsize=(2.8, 2.1))
labels = [p[0] for p in prog] + ["Design B: coarse-to-fine"]
vals = [p[1] for p in prog] + [gm(c2f)]
worst = [p[2] for p in prog] + [min(c2f)]
y = list(range(len(labels)))[::-1]
y[-1] -= 0.35  # a small gap before the reference bar
colors = [GREY] + [BLUE] * (len(prog) - 1) + [ORANGE]
ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=2)
ax.scatter(worst, y, marker="|", s=60, color=INK, linewidths=1.1, zorder=3)
for yi, v, w in zip(y, vals, worst):
    ax.text(v + 0.06, yi, "%.2f$\\times$" % v, va="center", ha="left", fontsize=7, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlim(0, 4.25)
ax.set_xlabel("Speed-up over the authors' 16-bit Base")
ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
ax.axvline(1, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
ax.tick_params(axis="y", length=0)
ax.text(4.22, y[-1] + 0.62, "$|$ = worst image", ha="right", va="center", fontsize=6.5, color=INK2)
fig.savefig(os.path.join(OUT, "fig_progress.pdf"))
plt.close(fig)

# ------------------------------------------------------------------ Fig. 3: per image
order = [im for c in ("Medical", "Satellite", "Photo") for im in sorted((i for i in IMAGES if CLASS[i] == c),
                                                                          key=lambda i: abest(i) / K(i, BEST))]
nice = {
    "ct_liver_mosaic8x8": "CT mosaic", "ct_liver_slice": "CT slice", "mr_head_mosaic8x8": "MRI mosaic",
    "mr_head_slice": "MRI slice", "s2_alps_b8a": "S-2 Alps", "s2_dhahran_b8a": "S-2 Dhahran",
}
name = lambda im: nice.get(im, im.replace("photo16_", "").replace("_iso_", " ISO ").replace("_", " "))
fig, ax = plt.subplots(figsize=(8.3, 1.95))
xs, x = [], 0.0
prev = None
for im in order:
    if prev is not None and CLASS[im] != CLASS[prev]:
        x += 0.6
    xs.append(x)
    x += 1
    prev = im
ccol = {"Medical": AQUA, "Satellite": ORANGE, "Photo": BLUE}
sp = [abest(im) / K(im, BEST) for im in order]
sb = [K(im, BASE) / K(im, BEST) for im in order]
ax.bar(xs, sp, width=0.72, color=[ccol[CLASS[im]] for im in order], edgecolor="white", linewidth=0.8, zorder=2)
for xi, v in zip(xs, sp):
    ax.text(xi, v + 0.06, "%.1f" % v, ha="center", va="bottom", fontsize=6, color=INK)
ax.set_xticks(xs)
ax.set_xticklabels([name(im) for im in order], rotation=35, ha="right", fontsize=6.5)
ax.set_ylabel("Speed-up over the authors'\nbest 16-bit variant")
ax.set_ylim(0, 6.2)
ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
ax.axhline(1, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
for c in ("Medical", "Satellite", "Photo"):
    idx = [i for i, im in enumerate(order) if CLASS[im] == c]
    ax.text((xs[idx[0]] + xs[idx[-1]]) / 2, 5.75, {"Medical": "Medical\n(CT, MRI)", "Satellite": "Satellite\n(Sentinel-2)",
                                                    "Photo": "Native 16-bit photographs"}[c],
            ha="center", va="center", fontsize=7, color=INK)
fig.savefig(os.path.join(OUT, "fig_images.pdf"))
plt.close(fig)

# ------------------------------------------------------------------ Fig. 4: bit depth
photos = [im for im in IMAGES if CLASS[im] == "Photo"]
smooth = [im for im in IMAGES if CLASS[im] != "Photo"]
SK = lambda im, v, b: float(S[im + ""][(v, b)]["kernel_ms_median"]) if (v, b) in S[im] else None
bits = (8, 10, 12, 14, 16)


def sweep_sum(ims, variant):
    return [sum(float(S[im][("%s@%d" % (variant, b), b)]["kernel_ms_median"]) for im in ims) for b in bits]


auth = sweep_sum(photos, BASE)
ours = sweep_sum(photos, BEST)
a8 = sum(min(float(S[im][(v, 8)]["kernel_ms_median"]) for v in AUTH8) for im in photos)
print("\n== bit depth, 15 photos, sum of kernel ms: authors Base %s, ours %s, authors best 8-bit %.1f" %
      (["%.0f" % v for v in auth], ["%.0f" % v for v in ours], a8))
print("   authors 16/8 %.2fx, ours 16/8 %.2fx; ours@16 / authors best 8-bit %.2f" % (auth[-1] / auth[0], ours[-1] / ours[0], ours[-1] / a8))
au_s, ou_s = sweep_sum(smooth, BASE), sweep_sum(smooth, BEST)
print("   smooth images: authors 16/8 %.2fx, ours 16/8 %.2fx" % (au_s[-1] / au_s[0], ou_s[-1] / ou_s[0]))
ph = {b: [0.0] * 4 for b in bits}
for im in photos:
    for b in bits:
        r = S[im][("%s@%d" % (BEST, b), b)]
        for i, p in enumerate(("copy", "tile", "border", "flatten")):
            ph[b][i] += float(r["phase_%s_ms" % p])
print("   ours, phases (copy, tile, border, flatten) at 8 / 12 / 16 bits: %s" % {b: [round(v, 1) for v in ph[b]] for b in (8, 12, 16)})
print("   phase growth 8 -> 16 bits: tile %.2fx, border %.2fx, flatten %.2fx" % tuple(ph[16][i] / ph[8][i] for i in (1, 2, 3)))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.5})
a1.plot(bits, auth, color=GREY, linewidth=1.6, marker="o", markersize=3.2, zorder=3)
a1.plot(bits, ours, color=BLUE, linewidth=1.6, marker="o", markersize=3.2, zorder=3)
a1.axhline(a8, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
a1.text(13.8, auth[3] + 20, "authors' 16-bit Base", fontsize=6.5, va="bottom", ha="right", color=INK)
a1.text(14.2, ours[3] - 22, "ours", fontsize=6.5, va="top", ha="left", color=INK)
a1.set_xticks(bits)
a1.set_xlim(7.6, 16.4)
a1.set_ylim(0, max(auth) * 1.08)
a1.set_xlabel("Bits per pixel (f >> (16 $-$ b))")
a1.set_ylabel("Kernel time, 15 photos (ms)")
a1.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
a1.set_title("(a)", fontsize=7.5, loc="left")
segs = [("tile", 1, BLUE), ("border", 2, ORANGE), ("flatten", 3, AQUA), ("copy", 0, YELLOW)]
xb = [0, 1, 2]
bb = (8, 12, 16)
bottom = [0.0, 0.0, 0.0]
for lab, i, c in segs:
    v = [ph[b][i] for b in bb]
    a2.bar(xb, v, bottom=bottom, width=0.62, color=c, edgecolor="white", linewidth=0.8, zorder=2)
    if lab in ("tile", "border"):
        a2.text(2.38, bottom[2] + v[2] / 2, lab, fontsize=6.5, va="center", ha="left", color=INK)
    bottom = [bt + vv for bt, vv in zip(bottom, v)]
a2.text(2.38, bottom[2] - 2, "flatten,\ncopy", fontsize=6, va="top", ha="left", color=INK2)
a2.set_xticks(xb)
a2.set_xticklabels(["8", "12", "16"])
a2.set_xlim(-0.5, 3.1)
a2.set_xlabel("Bits per pixel")
a2.set_ylabel("Ours, by phase (ms)")
a2.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
a2.set_title("(b)", fontsize=7.5, loc="left")
fig.savefig(os.path.join(OUT, "fig_bitdepth.pdf"))
plt.close(fig)
print("\nfigures written to", OUT)
