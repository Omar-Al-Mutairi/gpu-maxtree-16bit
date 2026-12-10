"""Build the generality set (cuda/data/real_ext/*.pgm) from the downloads of download_ext_images.sh, plus a synthetic
sweep with controlled max-tree structure.

    python cuda/tools/prepare_ext_images.py cuda/data/real_ext

Same rules as prepare_real_images.py: native 16-bit data kept as stored (signed data shifted to start at 0, which
keeps the order of values and so the max-tree). Two families are not integers at the source and are quantized:
  - Copernicus DEM (float metres): steps of 0.1 m (coarser only if the tile's range exceeds 6553 m).
  - nothing else: DSS plates, Sentinel-2, Cell Tracking Challenge, BBBC039 and the CT / MR volumes are 16-bit integers.
Families and licences: cuda/EXT_IMAGES.md.
"""
import io
import os
import sys
import zipfile

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "real_ext")
dl = os.path.join(root, "downloads")
rows = []


def save_pgm16(name, img, family, source):
    img = np.ascontiguousarray(img)
    assert img.ndim == 2 and img.dtype == np.uint16, (name, img.shape, img.dtype)
    with open(os.path.join(root, name + ".pgm"), "wb") as fh:
        fh.write(b"P5\n%d %d\n65535\n" % (img.shape[1], img.shape[0]))
        fh.write(img.astype(">u2").tobytes())
    rows.append((name, family, img.shape[1], img.shape[0], int(img.min()), int(img.max()), len(np.unique(img)), source))
    print("  wrote %-32s %5d x %5d  levels %6d" % (name, img.shape[1], img.shape[0], rows[-1][6]), flush=True)


def to_u16(a):
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return a
    a = a.astype(np.int64)
    a = a - a.min()
    assert a.max() <= 65535, a.max()
    return a.astype(np.uint16)


def mosaic(tiles, n):
    return np.vstack([np.hstack(tiles[r * n:(r + 1) * n]) for r in range(n)])


def have(*parts):
    p = os.path.join(dl, *parts)
    return p if os.path.exists(p) else None


# --- 1. Astronomy: DSS2 red plates (FITS, BITPIX 16) -------------------------------------------------------------
def read_fits(path):
    raw = open(path, "rb").read()
    cards, off = {}, 0
    while True:
        block = raw[off:off + 2880]
        off += 2880
        done = False
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                done = True
                break
            if card[8:10] == "= ":
                cards[key] = card[10:].split("/")[0].strip().strip("'").strip()
        if done:
            break
    bitpix, w, h = int(cards["BITPIX"]), int(cards["NAXIS1"]), int(cards["NAXIS2"])
    assert bitpix == 16, bitpix
    a = np.frombuffer(raw, dtype=">i2", count=w * h, offset=off).reshape(h, w).astype(np.int64)
    bzero, bscale = float(cards.get("BZERO", 0)), float(cards.get("BSCALE", 1))
    assert bscale == 1 and bzero == int(bzero), (bscale, bzero)
    return a + int(bzero)


ASTRO = "Digitized Sky Survey 2 (STScI/AURA, Palomar/UK Schmidt plates), free for research use with acknowledgement"
for f, name in [("m42_orion", "astro_m42_orion"), ("m31_andromeda", "astro_m31_andromeda"),
                ("galactic_center", "astro_galactic_center"), ("coma_cluster", "astro_coma_cluster"),
                ("carina_nebula", "astro_carina_nebula")]:
    p = have("astro", f + ".fits")
    if p:
        save_pgm16(name, to_u16(read_fits(p)), "astronomy", ASTRO)

# --- 2. Elevation: Copernicus DEM GLO-30 -------------------------------------------------------------------------
DEM = "Copernicus DEM GLO-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the EU and ESA"
for t, name in [("N46_00_E007_00", "dem_alps"), ("N27_00_E086_00", "dem_himalaya"), ("N26_00_E050_00", "dem_dhahran"),
                ("N36_00_W113_00", "dem_grand_canyon"), ("N52_00_E005_00", "dem_netherlands")]:
    p = have("dem", "Copernicus_DSM_COG_10_%s_DEM.tif" % t)
    if p:
        h = tifffile.imread(p).astype(np.float64)
        h[~np.isfinite(h)] = np.nanmin(h)
        lo, rng = h.min(), h.max() - h.min()
        step = 0.1 if rng / 0.1 <= 65535 else np.ceil(rng / 65535 / 0.05) * 0.05
        print("  %s: %.1f..%.1f m, step %.2f m" % (name, lo, h.max(), step))
        save_pgm16(name, np.round((h - lo) / step).astype(np.uint16), "elevation", DEM)

def ok_member(n):  # skip macOS resource forks stored in some zips
    return "__MACOSX" not in n and not os.path.basename(n).startswith("._")


# --- 3. Microscopy -----------------------------------------------------------------------------------------------
CTC = "Cell Tracking Challenge training data (celltrackingchallenge.net), free for research use, cite Ulman et al. 2017 / Maska et al. 2023"
for s, name in [("Fluo-N2DL-HeLa", "micro_hela"), ("Fluo-N2DH-GOWT1", "micro_gowt1"), ("Fluo-C2DL-MSC", "micro_msc")]:
    p = have("microscopy", s + ".zip")
    if not p:
        continue
    with zipfile.ZipFile(p) as z:
        frames = sorted(n for n in z.namelist() if "/01/" in n and n.lower().endswith(".tif") and ok_member(n))
        im = tifffile.imread(io.BytesIO(z.read(frames[len(frames) // 2])))
        print("  %s: %d frames, %s %s max %d" % (s, len(frames), im.shape, im.dtype, im.max()))
        save_pgm16(name + "_frame", to_u16(im), "microscopy", CTC)
        if s == "Fluo-N2DL-HeLa":  # 4x4 time-lapse mosaic: a bigger image of the same nature (as the CT mosaics)
            idx = np.linspace(0, len(frames) - 1, 16).round().astype(int)
            save_pgm16(name + "_mosaic4x4", to_u16(mosaic([tifffile.imread(io.BytesIO(z.read(frames[i]))) for i in idx], 4)),
                       "microscopy", CTC)
p = have("microscopy", "BBBC039_images.zip")
if p:
    BB = "BBBC039v1 (Broad Bioimage Benchmark Collection, Caicedo et al. 2019), CC0"
    with zipfile.ZipFile(p) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".tif") and ok_member(n))
        imgs = [tifffile.imread(io.BytesIO(z.read(n))) for n in names[:16]]
        print("  BBBC039: %d files, %s %s max %d" % (len(names), imgs[0].shape, imgs[0].dtype, imgs[0].max()))
        save_pgm16("micro_bbbc039_nuclei", to_u16(imgs[0]), "microscopy", BB)
        save_pgm16("micro_bbbc039_mosaic4x4", to_u16(mosaic(imgs, 4)), "microscopy", BB)

# --- 4. Medical: 3D Slicer sample volumes (slice + 8x8 mosaic, as in prepare_real_images.py) ---------------------
import gzip  # noqa: E402


def read_nrrd(path):
    raw = open(path, "rb").read()
    head, _, data = raw.partition(b"\n\n")
    fields = {}
    for line in head.decode("ascii", "replace").splitlines()[1:]:
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            fields[k.strip().lower()] = v.strip().lstrip("=").strip()
    types = {"short": "i2", "int16": "i2", "signed short": "i2", "ushort": "u2", "unsigned short": "u2",
             "uint16": "u2", "int": "i4", "int32": "i4", "uchar": "u1", "unsigned char": "u1", "float": "f4"}
    dt = np.dtype(types[fields["type"]]).newbyteorder("<" if fields.get("endian", "little") == "little" else ">")
    if fields.get("encoding", "raw") in ("gzip", "gz"):
        data = gzip.decompress(data)
    sizes = [int(s) for s in fields["sizes"].split()]
    return np.frombuffer(data, dtype=dt, count=int(np.prod(sizes))).reshape(sizes[::-1])  # (z, y, x)



for f, name, src in [("CT-chest.nrrd", "ct_chest", "3D Slicer CTChest sample data, donated without restrictions"),
                     ("CTA-cardio.nrrd", "cta_cardio", "3D Slicer CTACardio sample data, donated without restrictions"),
                     ("RegLib_C01_1.nrrd", "mr_brain_tumor", "3D Slicer MRBrainTumor1 (Registration Case Library), donated without restrictions"),
                     ("Panoramix-cropped.nrrd", "ct_panoramix", "3D Slicer Panoramix-cropped (OsiriX library), research use")]:
    p = have("slicer", f)
    if not p:
        continue
    v = read_nrrd(p)
    print("  %s: %s %s %d..%d" % (f, v.shape, v.dtype, v.min(), v.max()))
    z = v.shape[0]
    save_pgm16(name + "_slice", to_u16(v[z // 2]), "medical", src)
    n = 8 if z >= 64 else int(np.sqrt(z))
    idx = np.linspace(0, z - 1, n * n).round().astype(int)
    save_pgm16(name + "_mosaic%dx%d" % (n, n), to_u16(mosaic([v[i] for i in idx], n)), "medical", src)

# --- 5. Satellite: Sentinel-2 B8A --------------------------------------------------------------------------------
S2 = "Contains modified Copernicus Sentinel data 2026 (free and open)"
for f in ["riyadh", "nile_delta", "amazon", "rub_al_khali", "greenland", "tokyo"]:
    p = have("sentinel2", f + "_B8A.tif")
    if p:
        save_pgm16("s2_%s_b8a" % f, to_u16(tifffile.imread(p)), "satellite", S2)


# --- 6. Synthetic sweep: one knob at a time ----------------------------------------------------------------------
def spectral_noise(n, seed, beta):
    """Gaussian noise with amplitude spectrum ~ 1/f^beta (beta 0 = white, 1 = natural images, 2 = very smooth)."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spec = (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape)) / f ** beta
    spec[0, 0] = 0
    a = np.fft.irfft2(spec, s=(n, n))
    a = (a - a.min()) / (a.max() - a.min())
    return np.round(a * 65535).astype(np.uint16)


SYN = "synthetic, generated by prepare_ext_images.py (fixed seeds)"
N = 4096
for beta in (0.5, 1.0, 1.5, 2.0):  # roughness sweep: from noisy to very smooth
    save_pgm16("syn_spectral_b%02d" % round(beta * 10), spectral_noise(N, 11, beta), "synthetic", SYN)
base = spectral_noise(N, 11, 1.0)
for bits in (8, 10, 12):  # number of distinct levels: same picture, 2^bits levels
    save_pgm16("syn_spectral_b10_q%d" % bits, (base >> (16 - bits)).astype(np.uint16), "synthetic", SYN)
rng = np.random.default_rng(12)
save_pgm16("syn_white_noise", rng.integers(0, 65536, (N, N), dtype=np.uint16), "synthetic", SYN)  # most nodes
yy, xx = np.mgrid[0:N, 0:N]
save_pgm16("syn_ramp", np.round((xx + yy) / (2 * N - 2) * 65535).astype(np.uint16), "synthetic", SYN)  # one chain
# plateaus: 3,000 flat Voronoi cells with random levels (large flat zones, few nodes)
pts = rng.integers(0, N, (3000, 2))
lv = rng.integers(0, 65536, 3000, dtype=np.uint16)
from scipy.spatial import cKDTree  # noqa: E402

_, cell = cKDTree(pts).query(np.stack([yy.ravel(), xx.ravel()], 1), workers=-1)
save_pgm16("syn_plateaus", lv[cell].reshape(N, N), "synthetic", SYN)
# star field: 20,000 Gaussian blobs on a flat dark background with faint noise (many small peaks, astronomy-like)
img = np.zeros((N, N))
for _ in range(4):
    c = rng.integers(0, N, (5000, 2))
    amp = rng.pareto(1.5, 5000) * 2000
    sig = rng.uniform(0.8, 3.0, 5000)
    for (y, x), a, s in zip(c, amp, sig):
        r = int(3 * s) + 1
        y0, y1, x0, x1 = max(0, y - r), min(N, y + r + 1), max(0, x - r), min(N, x + r + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += a * np.exp(-((gy - y) ** 2 + (gx - x) ** 2) / (2 * s * s))
img += 1000 + rng.normal(0, 8, img.shape)
save_pgm16("syn_star_field", np.clip(np.round(img), 0, 65535).astype(np.uint16), "synthetic", SYN)

# --- summary -----------------------------------------------------------------------------------------------------
os.makedirs(os.path.join(root, "meta"), exist_ok=True)
with open(os.path.join(root, "meta", "ext_images.csv"), "w") as fh:
    fh.write("image,family,width,height,min,max,levels,source\n")
    for r in rows:
        fh.write('%s,%s,%d,%d,%d,%d,%d,"%s"\n' % r)
print("%d images written to %s" % (len(rows), root))
