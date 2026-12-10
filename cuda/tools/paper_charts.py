"""Charts and tables in the style of Blin et al., "Max-Tree Computation on GPUs" (IEEE TPDS 2022), for our runs.

    python cuda/tools/paper_charts.py

Reads every run folder cuda/results/paper_format/<HARDWARE>/raw.csv written by cuda/tools/paper_protocol.sh (one
folder per machine: the desktop now, servers later) and the paper's own numbers in
cuda/results/paper_format/paper_reference.csv. Writes to docs/figures/paper_comparison/:

  fig12_kernel.png / fig12_transfers.png   Fig. 12 style: throughput (GPix/s) per image, grouped by hardware, one bar
                                           per algorithm, value labels, error bars = std of the timed runs
  fig12_classes_kernel.png                 the same per image class (all images of a class processed as one set)
  fig13_ratio.png                          Fig. 13 style: processing-time ratio to the authors' 16-bit Base (lower is
                                           better), dashed line at 1, error bars = std over the images of a class
  table2_style.md / .csv                   Table 2 style: time per kernel (copy-in, local trees, global merge, flatten)
  table3_style.md / .csv                   Table 3 style: 8-bit vs 16-bit throughput, next to the paper's numbers
  table3_penalty.png                       Table 3 as one chart: how many times slower 16-bit is than 8-bit Base
  data_long.csv                            every value plotted (the chart inputs, for later comparison)
"""
import glob
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IN = os.path.join(ROOT, "cuda", "results", "paper_format")
OUT = os.path.join(ROOT, "docs", "figures", "paper_comparison")

# (bench variant, bits) -> display name, in plotting order; colours follow seaborn "deep" as in the paper
ALGOS = [
    (("CUDA_BASE", 8), "Base 8-bit (authors)"),
    (("CUDA_OPTIM_1D+grid", 8), "1D-optimized 8-bit (authors)"),
    (("CUDA_BASE_HDR", 16), "Base 16-bit (authors)"),
    (("CUDA_HALO_HDR", 16), "Halo 16-bit (authors)"),
    (("C2F sq pk", 16), "Design B: coarse-to-fine 16-bit (ours)"),
    (("TILE32 pk 1df", 16), "Design A 16-bit (ours)"),
    (("TILE32 pk 1df j", 16), "Design A + jumps 16-bit (ours)"),
    (("TILE32 pk 1df j sk ov", 16), "Design A + jumps + skeleton 16-bit (ours, best)"),
]
NAME = {k: v for k, v in ALGOS}
ORDER = [v for _, v in ALGOS]
PALETTE = dict(zip(ORDER, sns.color_palette("deep", len(ORDER))))
BASE16 = "Base 16-bit (authors)"
BEST = "Design A + jumps + skeleton 16-bit (ours, best)"

# the three rows of the paper's Fig. 12 were a satellite image, a scanned map and a medical image;
# our closest large images of each kind:
REPRESENTATIVE = [("s2_dhahran_b8a", "Satellite: Sentinel-2 Dhahran"), ("ct_liver_mosaic8x8", "Medical: CT liver mosaic"),
                  ("photo16_big_building", "Photo: big building (native 16-bit)")]


def image_class(img):
    if img.startswith(("ct_", "mr_")):
        return "Medical (CT, MRI)"
    if img.startswith("s2_"):
        return "Satellite (Sentinel-2)"
    if img == "photo16_zone_plate":
        return "Synthetic"
    return "Photos (native 16-bit)"


CLASSES = ["Medical (CT, MRI)", "Satellite (Sentinel-2)", "Photos (native 16-bit)"]


def load_runs():
    frames = []
    for path in sorted(glob.glob(os.path.join(IN, "*", "raw.csv"))):
        hw = os.path.basename(os.path.dirname(path))
        if "-ext" in hw:  # generality set (other images): cuda/tools/generality_report.py
            continue
        d = pd.read_csv(path)
        d["hardware"] = hw
        frames.append(d)
    if not frames:
        raise SystemExit("no runs under " + IN + " (run cuda/tools/paper_protocol.sh first)")
    d = pd.concat(frames, ignore_index=True)
    d["image"] = d["image"].str.replace(".pgm", "", regex=False)
    d["algorithm"] = [NAME.get((v, int(b))) for v, b in zip(d["variant"], d["bits"])]
    d = d[d["algorithm"].notna()].copy()
    d["mpix"] = d["width"] * d["height"] / 1e6
    d["class"] = d["image"].map(image_class)
    for col in ("kernel_ms_mean", "kernel_ms_std", "wall_ms_mean", "wall_ms_std"):
        if col not in d:
            d[col] = np.nan
    d["kernel_ms_mean"] = d["kernel_ms_mean"].fillna(d["kernel_ms_median"])
    d["kernel_ms_std"] = d["kernel_ms_std"].fillna(0.0)
    d["wall_ms_mean"] = d["wall_ms_mean"].fillna(d["wall_ms_median"])
    d["wall_ms_std"] = d["wall_ms_std"].fillna(0.0)
    for mode, t, sd in (("kernel", "kernel_ms_mean", "kernel_ms_std"), ("transfers", "wall_ms_mean", "wall_ms_std")):
        d[f"mpix_s_{mode}"] = d["mpix"] / (d[t] / 1e3)
        d[f"mpix_s_{mode}_std"] = d["mpix"] * 1e3 * d[sd] / d[t] ** 2  # first-order error propagation
    return d


def fmt(v):
    return f"{v / 1000:.1f}G" if v >= 1000 else f"{v:.0f}M"


def grouped_bars(ax, groups, series, values, errors, unit_div=1000.0, label_fmt=fmt, labels=True):
    """Paper Fig. 12 layout: groups on x, one bar per series, rotated value labels, small error bars."""
    n = len(series)
    width = 0.8 / max(n, 1)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        vals = np.array([values.get((g, s), np.nan) for g in groups])
        errs = np.array([errors.get((g, s), 0.0) for g in groups])
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals / unit_div, width, color=PALETTE[s], label=s, edgecolor="white", linewidth=0.5,
               yerr=errs / unit_div, error_kw=dict(ecolor="0.15", elinewidth=0.8, capsize=1.5))
        for p, v in zip(pos, vals):
            if labels and not math.isnan(v):
                ax.text(p, v / unit_div, label_fmt(v), rotation=45, ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)  # the paper draws horizontal grid lines only


def fig12(d, mode, path):
    hws = sorted(d["hardware"].unique())
    rows = [(img, title) for img, title in REPRESENTATIVE if img in set(d["image"])]
    present = [a for a in ORDER if a in set(d["algorithm"])]
    series = present if mode == "kernel" else [a for a in present if "16-bit" in a]
    fig, axes = plt.subplots(len(rows), 1, figsize=(max(7.5, 2.8 * len(hws) + 3.5), 3.2 * len(rows)), squeeze=False)
    top = 0
    for (img, title), ax in zip(rows, axes[:, 0]):
        sub = d[d["image"] == img]
        vals = {(r.hardware, r.algorithm): r[f"mpix_s_{mode}"] for _, r in sub.iterrows()}
        errs = {(r.hardware, r.algorithm): r[f"mpix_s_{mode}_std"] for _, r in sub.iterrows()}
        grouped_bars(ax, hws, series, vals, errs)
        mp = sub["mpix"].iloc[0]
        ax.set_title(f"{title} ({mp:.0f} MPix)", fontsize=10)
        ax.set_ylabel("GPix/s")
        top = max(top, max(vals.values()) / 1000)
    for ax in axes[:, 0]:
        ax.set_ylim(0, top * 1.25)
        sns.despine(ax=ax)
    axes[-1, 0].legend(title="Algorithm", fontsize=8, title_fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    what = "kernels only" if mode == "kernel" else "with memory transfers and allocation (wall time)"
    fig.suptitle(f"Max-tree throughput, 16-bit images ({what}); 8-bit = authors' kernels on f >> 8", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def class_totals(d, mode):
    t = "kernel_ms_mean" if mode == "kernel" else "wall_ms_mean"
    sd = "kernel_ms_std" if mode == "kernel" else "wall_ms_std"
    g = d[d["class"].isin(CLASSES)].groupby(["hardware", "class", "algorithm"])
    f = lambda s: pd.Series({"mpix": s["mpix"].sum(), "ms": s[t].sum(),
                             "ms_std": math.sqrt((s[sd] ** 2).sum()), "images": len(s)})
    try:  # pandas >= 2.2 (Windows PC); older pandas (Mac anaconda 2.1) has no include_groups
        out = g.apply(f, include_groups=False).reset_index()
    except TypeError:
        out = g.apply(f).reset_index()
    out["mpix_s"] = out["mpix"] / (out["ms"] / 1e3)
    out["mpix_s_std"] = out["mpix"] * 1e3 * out["ms_std"] / out["ms"] ** 2
    return out


def fig12_classes(d, path):
    tot = class_totals(d, "kernel")
    hws = sorted(d["hardware"].unique())
    present = [a for a in ORDER if a in set(d["algorithm"])]
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(max(7.5, 2.8 * len(hws) + 3.5), 3.2 * len(CLASSES)),
                             squeeze=False)
    for cls, ax in zip(CLASSES, axes[:, 0]):
        sub = tot[tot["class"] == cls]
        vals = {(r.hardware, r.algorithm): r.mpix_s for r in sub.itertuples()}
        errs = {(r.hardware, r.algorithm): r.mpix_s_std for r in sub.itertuples()}
        grouped_bars(ax, hws, present, vals, errs)
        n = int(sub["images"].max()) if len(sub) else 0
        ax.set_title(f"{cls}: {n} images processed as one set", fontsize=10)
        ax.set_ylabel("GPix/s")
        ax.set_ylim(0, max(vals.values()) / 1000 * 1.3)
        sns.despine(ax=ax)
    axes[-1, 0].legend(title="Algorithm", fontsize=8, title_fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Max-tree throughput per image class (kernels only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def ratios(d, mode):
    t = "kernel_ms_mean" if mode == "kernel" else "wall_ms_mean"
    base = d[d["algorithm"] == BASE16].set_index(["hardware", "image"])[t]
    r = d.copy()
    r["ratio"] = [row[t] / base.get((row["hardware"], row["image"]), np.nan) for _, row in r.iterrows()]
    return r[r["class"].isin(CLASSES) & r["ratio"].notna()]


def fig13(d, path):
    present = [a for a in ORDER if a in set(d["algorithm"]) and a != BASE16]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharey=False)
    for ax, mode, title in zip(axes, ("kernel", "transfers"), ("Kernels only", "With memory transfers and allocation")):
        r = ratios(d, mode)
        if mode == "transfers":
            r = r[r["algorithm"].str.contains("16-bit")]
        series = [a for a in present if a in set(r["algorithm"])]
        groups = CLASSES + ["All"]
        vals, errs = {}, {}
        for a in series:
            for g in groups:
                s = r[(r["algorithm"] == a) & ((r["class"] == g) | (g == "All"))]["ratio"]
                if len(s):
                    vals[(g, a)] = s.mean()
                    errs[(g, a)] = s.std(ddof=1) if len(s) > 1 else 0.0
        grouped_bars(ax, groups, series, vals, errs, unit_div=1.0, labels=False)  # no labels, as the paper's Fig. 13
        ax.axhline(1.0, ls="--", color="black", lw=1)
        ax.set_ylabel("Proc. time ratio")
        ax.set_title(f"{title}: time relative to the authors' 16-bit Base (lower is better)", fontsize=10)
        ax.set_ylim(0, max(1.15, max(vals.values()) * 1.25))
        sns.despine(ax=ax)
        ax.legend(title="Algorithm", fontsize=8, title_fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    hws = ", ".join(sorted(d["hardware"].unique()))
    fig.suptitle(f"Processing-time ratio, mean over the images of each class ({hws}); error bars = std over images",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def table3(d, ref):
    lines = ["# Table 3 style: 8-bit vs 16-bit throughput (MPix/s, kernel time, mean of the timed runs)", "",
             "Paper (Desktop 1, GTX 1650, 16-bit = luminance of RGB test images, Table 3):", "",
             "| Image | Base (8b) | Base (16b) | Halo (16b) | 16-bit penalty (Base) |", "|---|---:|---:|---:|---:|"]
    t3 = ref[ref["table_or_figure"] == "table3"]
    for img in ("Satellite", "Ancient Map", "Medical"):
        s = t3[t3["image"] == img]
        b8 = s[(s["bits"] == 8)]["mpix_s"].iloc[0]
        b16 = s[(s["bits"] == 16) & (s["algorithm"] == "Base")]["mpix_s"].iloc[0]
        h16 = s[(s["bits"] == 16) & (s["algorithm"] == "Halo")]["mpix_s"].iloc[0]
        lines.append(f"| {img} | {b8:.0f} | {b16:.1f} | {h16:.1f} | {b8 / b16:.0f}x slower |")
    rows = []
    for hw in sorted(d["hardware"].unique()):
        lines += ["", f"This work ({hw}; 8-bit = authors' kernels on f >> 8 of the same image):", "",
                  "| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | "
                  "16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        sub = d[d["hardware"] == hw]
        piv = sub.pivot_table(index="image", columns="algorithm", values="mpix_s_kernel")
        for img in [i for i, _ in REPRESENTATIVE] + sorted(set(piv.index) - {i for i, _ in REPRESENTATIVE}):
            if img not in piv.index:
                continue
            r = piv.loc[img]
            g = lambda a: r.get(a, np.nan)
            b8, o8, b16, h16, best = (g("Base 8-bit (authors)"), g("1D-optimized 8-bit (authors)"), g(BASE16),
                                      g("Halo 16-bit (authors)"), g(BEST))
            best8 = np.nanmax([b8, o8])
            lines.append(f"| {img} | {b8:.0f} | {o8:.0f} | {b16:.0f} | {h16:.0f} | **{best:.0f}** | {best / b16:.2f}x | "
                         f"{b8 / b16:.1f}x | {best8 / best:.2f}x |")
            rows.append(dict(hardware=hw, image=img, cls=image_class(img), base8=b8, opt1d8=o8, base16=b16, halo16=h16,
                             best16=best, speedup_vs_base16=best / b16, penalty_authors=b8 / b16,
                             penalty_ours_vs_best8=best8 / best))
        gm = lambda xs: math.exp(np.mean(np.log(xs)))
        tab = pd.DataFrame([x for x in rows if x["hardware"] == hw])
        lines += ["", "| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | "
                      "16-bit penalty: ours vs best 8b |", "|---|---:|---:|---:|"]
        for cls in CLASSES + ["All 21 images"]:
            s = tab if cls.startswith("All") else tab[tab["cls"] == cls]
            if len(s):
                lines.append(f"| {cls} | {gm(s['speedup_vs_base16']):.2f}x | {gm(s['penalty_authors']):.1f}x | "
                             f"{gm(s['penalty_ours_vs_best8']):.2f}x |")
    lines += ["", "Penalty = time on 16 bits / time on 8 bits of the same image (paper: \"about 30 times slower\").",
              "Caution: on CT, MRI and Sentinel-2, f >> 8 keeps only 1-61 levels, so the 8-bit reference is nearly flat",
              "and the penalty there overstates the bit-depth cost (true-content MRI: 1.12x on 2026-10-14)."]
    open(os.path.join(OUT, "table3_style.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table3_style.csv"), index=False)


def table2(d, ref):
    lines = ["# Table 2 style: processing time of each kernel (ms, last timed call) and share of the total", "",
             "Paper (Desktop 1, GTX 1650, 8-bit images, Base algorithm): local trees 49-61%, global merge 25-40%,",
             "flatten 9-14% (Table 2; the input copy is outside the paper's kernel time).", ""]
    rows = []
    for hw in sorted(d["hardware"].unique()):
        lines += [f"This work ({hw}), our best 16-bit variant (copy-in is inside our timed window):", "",
                  "| Image | Copy-in | Local trees | Merge global | Flatten | Total |", "|---|---:|---:|---:|---:|---:|"]
        sub = d[(d["hardware"] == hw) & (d["algorithm"] == BEST)]
        order = [i for i, _ in REPRESENTATIVE] + sorted(set(sub["image"]) - {i for i, _ in REPRESENTATIVE})
        for img in order:
            s = sub[sub["image"] == img]
            if not len(s) or pd.isna(s["phase_tile_ms"].iloc[0]):
                continue
            c, t, b, f = (float(s[k].iloc[0]) for k in ("phase_copy_ms", "phase_tile_ms", "phase_border_ms",
                                                        "phase_flatten_ms"))
            tot = c + t + b + f
            cell = lambda v: f"{v:.2f} ({100 * v / tot:.0f}%)"
            lines.append(f"| {img} | {cell(c)} | {cell(t)} | {cell(b)} | {cell(f)} | {tot:.2f} |")
            rows.append(dict(hardware=hw, image=img, cls=image_class(img), copy_ms=c, tile_ms=t, border_ms=b,
                             flatten_ms=f, total_ms=tot))
        tab = pd.DataFrame([x for x in rows if x["hardware"] == hw])
        lines += ["", "| Class (sum over its images) | Copy-in | Local trees | Merge global | Flatten |", "|---|---:|---:|---:|---:|"]
        for cls in CLASSES:
            s = tab[tab["cls"] == cls]
            if len(s):
                tot = s["total_ms"].sum()
                lines.append("| " + cls + " | " + " | ".join(f"{100 * s[k].sum() / tot:.0f}%" for k in
                                                             ("copy_ms", "tile_ms", "border_ms", "flatten_ms")) + " |")
        lines.append("")
    open(os.path.join(OUT, "table2_style.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table2_style.csv"), index=False)


def fig_penalty(d, ref, path):
    """The paper's headline 16-bit result (Table 3) as one number per group: how many times slower than the authors'
    8-bit Base on the same image. Comparable across GPUs because it is a ratio measured on one machine."""
    groups = ["Paper, Table 3\n(GTX 1650, 3 images)"] + [c.replace(" (", "\n(") for c in CLASSES]
    series = ["Base 16-bit (authors)", "Halo 16-bit (authors)", BEST]
    vals, errs = {}, {}
    t3 = ref[ref["table_or_figure"] == "table3"]
    for algo, name in (("Base", "Base 16-bit (authors)"), ("Halo", "Halo 16-bit (authors)")):
        pen = []
        for img in ("Satellite", "Ancient Map", "Medical"):
            s = t3[t3["image"] == img]
            b8 = s[s["bits"] == 8]["mpix_s"].iloc[0]
            pen.append(b8 / s[(s["bits"] == 16) & (s["algorithm"] == algo)]["mpix_s"].iloc[0])
        vals[(groups[0], name)] = float(np.exp(np.mean(np.log(pen))))
    hw = sorted(d["hardware"].unique())[0]
    sub = d[d["hardware"] == hw]
    piv = sub.pivot_table(index="image", columns="algorithm", values="kernel_ms_mean")
    for g, cls in zip(groups[1:], CLASSES):
        imgs = [i for i in piv.index if image_class(i) == cls]
        for a in series:
            r = np.log(piv.loc[imgs, a] / piv.loc[imgs, "Base 8-bit (authors)"])
            vals[(g, a)] = float(np.exp(r.mean()))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped_bars(ax, groups, series, vals, errs, unit_div=1.0, label_fmt=lambda v: f"{v:.1f}x")
    ax.axhline(1.0, ls="--", color="black", lw=1)
    ax.set_yscale("log")
    ax.set_ylabel("16-bit time / 8-bit Base time")
    ax.set_title(f"How much slower 16-bit is than the authors' 8-bit Base on the same image (geometric mean; lower is "
                 f"better)\nPaper: GTX 1650. This work: {hw}, 8-bit = f >> 8 (nearly flat on CT, MRI, Sentinel-2)",
                 fontsize=9.5)
    sns.despine(ax=ax)
    ax.legend(title="Algorithm", fontsize=8, title_fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({"grid.color": "0.88", "axes.edgecolor": "0.3"})
    d = load_runs()
    ref = pd.read_csv(os.path.join(IN, "paper_reference.csv"), comment="#")
    d.to_csv(os.path.join(OUT, "data_long.csv"), index=False)
    fig12(d, "kernel", os.path.join(OUT, "fig12_kernel.png"))
    fig12(d, "transfers", os.path.join(OUT, "fig12_transfers.png"))
    fig12_classes(d, os.path.join(OUT, "fig12_classes_kernel.png"))
    fig13(d, os.path.join(OUT, "fig13_ratio.png"))
    fig_penalty(d, ref, os.path.join(OUT, "table3_penalty.png"))
    table3(d, ref)
    table2(d, ref)
    print("written to", OUT)


if __name__ == "__main__":
    main()
