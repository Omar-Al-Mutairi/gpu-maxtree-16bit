"""Generality study (instructor feedback 2026-12-09): does the speed-up hold across image families and tree shapes?

    python cuda/tools/generality_report.py > cuda/results/generality/summary.md

Reads every machine under cuda/results/paper_format/ (the 21 original images in <GPU>/, the generality set in
<GPU>-ext/, both from paper_protocol.sh) and the tree descriptors in cuda/results/generality/tree_descriptors.csv
(tree_descriptors.py). Writes per-image speed-ups (per_image.csv), figures (docs/figures/generality/) and a Markdown
summary on stdout. Speed-up = authors' kernel time / ours, median of 10 runs, input copy included (paper protocol).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PF = os.path.join(ROOT, "cuda", "results", "paper_format")
OUT = os.path.join(ROOT, "cuda", "results", "generality")
FIG = os.path.join(ROOT, "docs", "figures", "generality")
BEST = "TILE32 pk 1df j sk ov"
STEPS = ["TILE32 pk 1df", "TILE32 pk 1df j", "TILE32 pk 1df j sk", BEST]
STEP_NAMES = ["tiles+record+column", "+ jumps", "+ skeleton", "+ overlap"]
AUTHORS = ["CUDA_BASE_HDR", "CUDA_HALO_HDR", "CUDA_BASE_HDR+grid"]
FAMILIES = ["photo", "medical", "satellite", "astronomy", "elevation", "microscopy", "synthetic"]
COLORS = {"photo": "#4C72B0", "medical": "#DD8452", "satellite": "#55A868", "astronomy": "#8172B3",
          "elevation": "#937860", "microscopy": "#DA8BC3", "synthetic": "#8C8C8C"}


def family(img):
    for pre, fam in [("photo16_", "photo"), ("ct_", "medical"), ("cta_", "medical"), ("mr_", "medical"),
                     ("s2_", "satellite"), ("astro_", "astronomy"), ("dem_", "elevation"), ("micro_", "microscopy"),
                     ("syn_", "synthetic")]:
        if img.startswith(pre):
            return fam
    return "other"


def gmean(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def load():
    rows = []
    for d in sorted(glob.glob(os.path.join(PF, "*", "raw.csv"))):
        label = os.path.basename(os.path.dirname(d))
        gpu, subset = (label.split("-ext")[0], "new") if "-ext" in label else (label, "original")  # -ext, -ext2 ...
        # A6000: the first generality run landed on a node whose host-to-device copy runs at 5.6 GB/s (12.1 on the
        # control node, 25 on the node of the original 21 images). The control node is the A6000 result; the slow
        # node is kept as a separate column (node effect).
        if label == "JRCAI-A6000-ext":
            gpu = "JRCAI-A6000-slowcopy"
        elif label == "JRCAI-A6000-node2-ext":
            gpu = "JRCAI-A6000"
        r = pd.read_csv(d)
        assert (r.mismatches == 0).all(), f"mismatches in {d}"
        p = r.pivot_table(index="image", columns="variant", values="kernel_ms_median")
        for img, x in p.iterrows():
            base, auth = x["CUDA_BASE_HDR"], x[AUTHORS].min()
            row = dict(gpu=gpu, subset=subset, image=img, family=family(img), base_ms=base, best_ms=x[BEST],
                       vs_base=base / x[BEST], vs_authors_best=auth / x[BEST], designB_vs_base=base / x["C2F sq pk"])
            for s, n in zip(STEPS, STEP_NAMES):
                row["step " + n] = base / x[s]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    df = load()
    desc_path = os.path.join(OUT, "tree_descriptors.csv")
    desc = pd.read_csv(desc_path) if os.path.exists(desc_path) else None
    if desc is not None:
        df = df.merge(desc, on="image", how="left")
    df.to_csv(os.path.join(OUT, "per_image.csv"), index=False, float_format="%.4f")
    gpus = [g for g in ["Desktop-RTX5060", "JRCAI-A4500", "JRCAI-A5000", "JRCAI-A6000", "JRCAI-RTX3090", "JRCAI-A100",
                        "JRCAI-A6000-slowcopy"] if g in set(df.gpu)]
    fams = [f for f in FAMILIES if f in set(df.family)]

    print("# Generality study: speed-up of the final method by image family and tree shape\n")
    print(f"Final method `{BEST}`; speed-up = authors' kernel time / ours (median of 10 runs, input copy included).")
    print("Every row is exact (0 mismatches against the CPU reference).\n")
    print("## Images per family\n")
    cnt = df.drop_duplicates("image").groupby(["family", "subset"]).size().unstack(fill_value=0)
    print("| family | original 21 | new | total |\n|---|---:|---:|---:|")
    for f in fams:
        o = int(cnt.loc[f].get("original", 0)) if f in cnt.index else 0
        n = int(cnt.loc[f].get("new", 0)) if f in cnt.index else 0
        print(f"| {f} | {o} | {n} | {o + n} |")
    print(f"| **all** | {int(cnt.get('original', pd.Series()).sum())} | {int(cnt.get('new', pd.Series()).sum())} | "
          f"{df.image.nunique()} |\n")

    for metric, title in [("vs_base", "vs the authors' 16-bit BASE"), ("vs_authors_best", "vs the authors' best 16-bit kernel")]:
        print(f"## Speed-up {title}: geometric mean (worst image) per family and GPU\n")
        print("| family | " + " | ".join(g.replace("JRCAI-", "") for g in gpus) + " |")
        print("|---|" + "---:|" * len(gpus))
        for f in fams + ["all"]:
            cells = []
            for g in gpus:
                s = df[(df.gpu == g) & ((df.family == f) | (f == "all"))][metric]
                cells.append(f"{gmean(s):.2f}x ({s.min():.2f})" if len(s) else "-")
            print(f"| {'**all**' if f == 'all' else f} | " + " | ".join(cells) + " |")
        print("| images | " + " | ".join(str(df[df.gpu == g].image.nunique()) for g in gpus) + " |")
        print()
    print("## New images only (41 images, 6 families): speed-up vs BASE, geometric mean (worst image)\n")
    gn = [g for g in gpus if len(df[(df.gpu == g) & (df.subset == "new")])]
    print("| family | " + " | ".join(g.replace("JRCAI-", "") for g in gn) + " |")
    print("|---|" + "---:|" * len(gn))
    for f in fams + ["all"]:
        cells = []
        for g in gn:
            s_ = df[(df.gpu == g) & (df.subset == "new") & ((df.family == f) | (f == "all"))].vs_base
            cells.append(f"{gmean(s_):.2f}x ({s_.min():.2f})" if len(s_) else "-")
        if any(c != "-" for c in cells):
            print(f"| {'**all new**' if f == 'all' else f} | " + " | ".join(cells) + " |")
    print()
    slow = df[df.vs_base < 1.0]
    print(f"Images where the final method is slower than BASE: {len(slow)} of {len(df)} image x GPU rows.")
    if len(slow):
        print(slow[["gpu", "image", "vs_base"]].to_string(index=False))
    print()
    print("## Does every step help on every family? (geomean over GPUs and images, speed-up vs BASE after each step)\n")
    print("| family | " + " | ".join(STEP_NAMES) + " |\n|---|" + "---:|" * len(STEPS))
    for f in fams:
        s = df[df.family == f]
        print(f"| {f} | " + " | ".join(f"{gmean(s['step ' + n]):.2f}x" for n in STEP_NAMES) + " |")
    print()

    if desc is not None and df.depth_mean.notna().any():
        cols = ["nodes_per_px", "leaf_share", "depth_mean", "chain_share", "span_share", "flat_edges", "flat_tiles",
                "levels", "pixels"]
        print("## Speed-up vs tree shape: Spearman rank correlation (per GPU, all images)\n")
        print("| descriptor | " + " | ".join(g.replace("JRCAI-", "") for g in gpus) + " |")
        print("|---|" + "---:|" * len(gpus))
        for c in cols:
            vals = []
            for g in gpus:
                s = df[df.gpu == g][[c, "vs_base"]].dropna()
                vals.append(f"{s[c].rank().corr(s.vs_base.rank()):+.2f}" if len(s) > 3 else "-")
            print(f"| {c} | " + " | ".join(vals) + " |")
        print()
        rng = df.drop_duplicates("image")
        print("## Range of tree shapes covered: original 21 images vs all images\n")
        print("| descriptor | original 21: min - max | all images: min - max | lowest | highest |\n|---|---|---|---|---|")
        for c in cols:
            s = rng[["image", "subset", c]].dropna()
            o = s[s.subset == "original"][c]
            if len(s):
                print(f"| {c} | {o.min():.3g} - {o.max():.3g} | {s[c].min():.3g} - {s[c].max():.3g} | "
                      f"{s.loc[s[c].idxmin(), 'image'].replace('.pgm', '')} | {s.loc[s[c].idxmax(), 'image'].replace('.pgm', '')} |")
        print()
        figure_descriptors(df, gpus)
    figure_families(df, gpus, fams)
    print("Figures: `docs/figures/generality/` (fig_families.png, fig_tree_shape.png). Per-image numbers: "
          "`cuda/results/generality/per_image.csv`.")


def figure_families(df, gpus, fams):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, metric, title in [(axes[0], "vs_base", "vs authors' 16-bit BASE"),
                              (axes[1], "vs_authors_best", "vs authors' best 16-bit kernel")]:
        for i, f in enumerate(fams):
            for j, g in enumerate(gpus):
                s = df[(df.family == f) & (df.gpu == g)][metric]
                x = i + (j - (len(gpus) - 1) / 2) * 0.12
                ax.scatter(np.full(len(s), x), s, s=9, color=COLORS[f], alpha=0.55, linewidths=0)
            s = df[df.family == f][metric]
            ax.hlines(gmean(s), i - 0.4, i + 0.4, color="k", lw=1.5)
        ax.axhline(1, color="r", lw=0.8, ls="--")
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels([f"{f}\n(n={df[df.family == f].image.nunique()})" for f in fams], fontsize=8)
        ax.set_ylabel("speed-up (x, log scale)")
        ax.set_title(title, fontsize=10)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 4, 8, 16])
        ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
    fig.suptitle(f"Final method on {df.image.nunique()} images x {len(gpus)} GPUs (dots: image x GPU; bar: geomean)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_families.png"), dpi=160)
    fig.savefig(os.path.join(FIG, "fig_families.pdf"))
    plt.close(fig)


def figure_descriptors(df, gpus, ref="JRCAI-A5000"):
    """One GPU that ran all images (same node, same day for the new set), so GPUs with other image sets do not mix."""
    m = df[df.gpu == ref].groupby("image").agg(vs_base=("vs_base", gmean), family=("family", "first"),
                                nodes_per_px=("nodes_per_px", "first"), depth_mean=("depth_mean", "first"),
                                span_share=("span_share", "first"), chain_share=("chain_share", "first"),
                                flat_tiles=("flat_tiles", "first"), levels=("levels", "first")).reset_index()
    cols = [("nodes_per_px", "nodes / pixel", False), ("depth_mean", "mean node depth", True),
            ("span_share", "pixels in tile-crossing nodes", False), ("chain_share", "dominant-chain share", False),
            ("flat_tiles", "flat 32x32 tiles", False), ("levels", "distinct levels", True)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, (c, lab, logx) in zip(axes.ravel(), cols):
        for f in FAMILIES:
            s = m[m.family == f]
            if len(s):
                ax.scatter(s[c] + (1 if logx else 0), s.vs_base, s=18, color=COLORS[f], label=f, alpha=0.85)
        if logx:
            ax.set_xscale("log")
        ax.axhline(1, color="r", lw=0.8, ls="--")
        rho = m[c].rank().corr(m.vs_base.rank())
        ax.set_title(f"{lab}  (Spearman {rho:+.2f})", fontsize=9)
        ax.set_ylabel("speed-up vs BASE (log)", fontsize=7)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 4, 8, 16])
        ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Speed-up vs max-tree shape on the {ref.replace('JRCAI-', 'RTX ')} ({len(m)} images, each dot an image)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_tree_shape.png"), dpi=160)
    fig.savefig(os.path.join(FIG, "fig_tree_shape.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
