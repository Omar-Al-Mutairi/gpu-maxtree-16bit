"""Max-tree structure descriptors per image (CPU, exact max-tree by union-find, Berger et al. 2007, 4-connectivity).

    python cuda/tools/tree_descriptors.py OUT.csv IMAGE.pgm [IMAGE.pgm ...]

The speed of the GPU method depends on the shape of the tree, not on what the picture shows. These numbers describe
that shape, so the generality study can ask "on which tree shapes does the speed-up hold?" instead of "on which
image types?". Columns:
  pixels, levels        image size and distinct gray values
  nodes_per_px          max-tree nodes / pixels (1 = every pixel its own node, e.g. white noise)
  leaf_share            leaves / nodes (many small peaks -> high)
  depth_mean, depth_max node depth (ancestors from the root), pixel-weighted mean and maximum: the chain lengths
                        the union-find walks have to climb
  chain_share           pixels in the nodes of the dominant chain (from the root, always into the child with the
                        largest area) / pixels: one long chain that many tiles share -> high
  span_share            pixels whose node (connected flat zone of the tree) crosses a 32x32 tile edge / pixels:
                        the work the border merge has to join across tiles
  flat_edges            4-neighbour edges with equal values / edges
  flat_tiles            32x32 tiles with a single value / tiles (skipped by the flat-tile vote)
  rough                 mean |f(p)-f(q)| over 4-neighbour edges, in units of the automatic coarse step 2^s
"""
import os
import sys

import numpy as np
from numba import njit


def load_pgm(path):
    data = open(path, "rb").read()
    i1 = data.index(b"\n")
    i2 = data.index(b"\n", i1 + 1)
    i3 = data.index(b"\n", i2 + 1)
    w, h = map(int, data[i1 + 1:i2].split())
    maxv = int(data[i2 + 1:i3])
    return np.frombuffer(data[i3 + 1:], dtype=">u2" if maxv > 255 else "u1", count=w * h).reshape(h, w).astype(np.uint16)


@njit(cache=True)
def _find(zpar, p):
    r = p
    while zpar[r] != r:
        r = zpar[r]
    while zpar[p] != r:  # path compression
        q = zpar[p]
        zpar[p] = r
        p = q
    return r


@njit(cache=True)
def _max_tree(f, order, h, w):
    """Union-find max-tree (pixels from brightest to darkest), then canonical form; returns parent and the
    root-first order (every parent before its children)."""
    n = f.size
    parent = np.empty(n, np.int32)
    zpar = -np.ones(n, np.int32)
    for i in range(n):
        p = order[i]
        parent[p] = p
        zpar[p] = p
        y, x = p // w, p % w
        for k in range(4):
            if k == 0:
                if x == 0:
                    continue
                q = p - 1
            elif k == 1:
                if x == w - 1:
                    continue
                q = p + 1
            elif k == 2:
                if y == 0:
                    continue
                q = p - w
            else:
                if y == h - 1:
                    continue
                q = p + w
            if zpar[q] < 0:
                continue
            r = _find(zpar, q)
            if r != p:
                parent[r] = p
                zpar[r] = p
    trav = order[::-1].copy()
    for i in range(n):
        p = trav[i]
        q = parent[p]
        if f[parent[q]] == f[q]:
            parent[p] = parent[q]
    return parent, trav


def max_tree(img):
    h, w = img.shape
    f = img.ravel()
    order = np.argsort(np.uint16(65535) - f, kind="stable").astype(np.int32)  # brightest first
    return _max_tree(f, order, h, w)


@njit(cache=True)
def tree_stats(f, parent, trav, width, tile):
    n = f.size
    node = np.empty(n, np.int32)  # canonical pixel of each pixel's node
    for p in range(n):
        q = parent[p]
        node[p] = p if (q == p or f[q] != f[p]) else q
    own = np.zeros(n, np.int32)
    for p in range(n):
        own[node[p]] += 1
    depth = np.zeros(n, np.int32)
    nchild = np.zeros(n, np.int32)
    nodes = 0
    for i in range(n):  # root first, parents before children
        p = trav[i]
        if node[p] != p:
            continue
        nodes += 1
        q = parent[p]
        if q != p:
            depth[p] = depth[q] + 1
            nchild[q] += 1
    area = own.copy()
    for i in range(n - 1, -1, -1):
        p = trav[i]
        if node[p] == p and parent[p] != p:
            area[parent[p]] += area[p]
    best = -np.ones(n, np.int32)
    for p in range(n):
        if node[p] == p and parent[p] != p:
            q = parent[p]
            if best[q] < 0 or area[p] > area[best[q]]:
                best[q] = p
    root = trav[0]
    chain = 0
    r = root
    while r >= 0:
        chain += own[r]
        r = best[r]
    leaves = 0
    dsum = 0.0
    dmax = 0
    for p in range(n):
        if node[p] == p:
            if nchild[p] == 0:
                leaves += 1
            dsum += float(depth[p]) * float(own[p])
            if depth[p] > dmax:
                dmax = depth[p]
    tiles_x = (width + tile - 1) // tile
    tile_of = -np.ones(n, np.int32)
    multi = np.zeros(n, np.bool_)
    for p in range(n):
        t = (p // width) // tile * tiles_x + (p % width) // tile
        c = node[p]
        if tile_of[c] < 0:
            tile_of[c] = t
        elif tile_of[c] != t:
            multi[c] = True
    span = 0
    for p in range(n):
        if multi[node[p]]:
            span += 1
    return nodes, leaves, dsum / n, dmax, chain, span


def describe(path, tile=32):
    img = load_pgm(path)
    h, w = img.shape
    parent, trav = max_tree(img)
    nodes, leaves, dmean, dmax, chain, span = tree_stats(img.ravel(), parent, trav, w, tile)
    f = img.astype(np.int32)
    dx, dy = np.abs(np.diff(f, axis=1)), np.abs(np.diff(f, axis=0))
    edges = dx.size + dy.size
    s = max(0, int(f.max()).bit_length() - 8)
    th, tw = h // tile, w // tile
    t = f[:th * tile, :tw * tile].reshape(th, tile, tw, tile)
    flat_tiles = float(((t.max(axis=(1, 3)) - t.min(axis=(1, 3))) == 0).mean()) if th and tw else 0.0
    n = h * w
    return dict(image=os.path.basename(path), pixels=n, levels=len(np.unique(img)), nodes_per_px=nodes / n,
                leaf_share=leaves / nodes, depth_mean=dmean, depth_max=dmax, chain_share=chain / n,
                span_share=span / n, flat_edges=((dx == 0).sum() + (dy == 0).sum()) / edges, flat_tiles=flat_tiles,
                rough=(dx.sum() + dy.sum()) / edges / (1 << s))


if __name__ == "__main__":
    out, paths = sys.argv[1], sys.argv[2:]
    done = set()
    if os.path.exists(out):
        done = {line.split(",")[0] for line in open(out)}
    new = not os.path.exists(out)
    with open(out, "a") as fh:
        cols = ["image", "pixels", "levels", "nodes_per_px", "leaf_share", "depth_mean", "depth_max", "chain_share",
                "span_share", "flat_edges", "flat_tiles", "rough"]
        if new:
            fh.write(",".join(cols) + "\n")
        for p in paths:
            if os.path.basename(p) in done:
                continue
            d = describe(p)
            fh.write(",".join(str(round(d[c], 6)) if isinstance(d[c], float) else str(d[c]) for c in cols) + "\n")
            fh.flush()
            print("%-34s nodes/px %.3f  depth %.0f/%d  chain %.2f  span %.2f" % (
                d["image"], d["nodes_per_px"], d["depth_mean"], d["depth_max"], d["chain_share"], d["span_share"]),
                flush=True)
