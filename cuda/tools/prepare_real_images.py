"""Convert the downloaded real images (cuda/data/real/downloads) to 16-bit PGM files for maxtree_bench.

    python cuda/tools/prepare_real_images.py cuda/data/real

Sources, licences and URLs: cuda/data/README-real-images.md (committed); the data itself is not committed.
Values are kept as stored (no contrast stretch): a CT stored as 12-bit in a 16-bit container stays that way,
which is the realistic case. The max-tree only depends on the order of values, so any stretch would give the
same tree but a different coarse split.
"""
import gzip
import io
import os
import sys
import zipfile

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "real")
dl = os.path.join(root, "downloads")
rows = []


def save_pgm16(name, img, source):
    img = np.ascontiguousarray(img)
    assert img.ndim == 2 and img.dtype == np.uint16, (name, img.shape, img.dtype)
    path = os.path.join(root, name + ".pgm")
    with open(path, "wb") as fh:
        fh.write(b"P5\n%d %d\n65535\n" % (img.shape[1], img.shape[0]))
        fh.write(img.astype(">u2").tobytes())
    c = img >> max(0, int(img.max()).bit_length() - 8)  # coarse image at the automatic split
    cross = ((c[:, 1:] != c[:, :-1]).sum() + (c[1:, :] != c[:-1, :]).sum()) / (c[:, 1:].size + c[1:, :].size)
    rows.append((name, img.shape[1], img.shape[0], int(img.min()), int(img.max()), len(np.unique(img)), cross, source))


def to_u16(a):
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return a
    a = a.astype(np.int64)
    a = a - a.min()  # signed (CT in Hounsfield units) -> non-negative, order preserved
    assert a.max() <= 65535, a.max()
    return a.astype(np.uint16)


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


def volume_images(name, vol, source):
    z = vol.shape[0]
    save_pgm16(name + "_slice", to_u16(vol[z // 2]), source)
    n = 8 if z >= 64 else int(np.sqrt(z))
    idx = np.linspace(0, z - 1, n * n).round().astype(int)
    tiles = [vol[i] for i in idx]
    mosaic = np.vstack([np.hstack(tiles[r * n:(r + 1) * n]) for r in range(n)])
    save_pgm16(name + "_mosaic%dx%d" % (n, n), to_u16(mosaic), source)


# --- CT / MRI (3D Slicer sample data) ----------------------------------------------------------------------------
for fname, name, src in [("CTLiver.nrrd", "ct_liver", "Medical Segmentation Decathlon liver_100 via 3D Slicer, CC-BY-SA 4.0"),
                         ("MR-head.nrrd", "mr_head", "3D Slicer MRHead, donated without restrictions")]:
    p = os.path.join(dl, "slicer", fname)
    if os.path.exists(p):
        v = read_nrrd(p)
        print(fname, v.shape, v.dtype, v.min(), v.max())
        volume_images(name, v, src)

# --- Sentinel-2 L2A, band B8A (865 nm), 20 m ---------------------------------------------------------------------
import tifffile  # noqa: E402

for fname, name in [("S2C_39RUJ_20260930_B8A.tif", "s2_dhahran_b8a"), ("S2C_32TLS_20260927_B8A.tif", "s2_alps_b8a")]:
    p = os.path.join(dl, "sentinel2", fname)
    if os.path.exists(p):
        img = tifffile.imread(p)
        print(fname, img.shape, img.dtype)
        save_pgm16(name, to_u16(img), "Contains modified Copernicus Sentinel data 2026 (free and open)")

# --- imagecompression.info gray 16-bit photos --------------------------------------------------------------------
p = os.path.join(dl, "imagecompression", "gray16bit.zip")
if os.path.exists(p):
    with zipfile.ZipFile(p) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if info.is_dir() or not base.lower().endswith((".pgm", ".ppm", ".pnm")):
                continue
            buf = z.read(info)
            f = io.BytesIO(buf)
            magic = f.readline().strip()
            tok = []
            while len(tok) < 3:
                line = f.readline()
                if not line.startswith(b"#"):
                    tok += line.split()
            w, h, maxv = map(int, tok[:3])
            data = np.frombuffer(buf[f.tell():], dtype=">u2" if maxv > 255 else "u1", count=w * h).reshape(h, w)
            print(base, magic, w, h, maxv)
            save_pgm16("photo16_" + os.path.splitext(base)[0], data.astype(np.uint16),
                       "imagecompression.info gray 16-bit set (c) respective owners, free redistribution")

# --- BBBC008 microscopy ------------------------------------------------------------------------------------------
p = os.path.join(dl, "bbbc008", "BBBC008_v1_images.zip")
if os.path.exists(p):
    with zipfile.ZipFile(p) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith((".tif", ".tiff")))
        print("BBBC008 files:", len(names), names[:3])
        imgs = [tifffile.imread(io.BytesIO(z.read(n))) for n in names]
        print("BBBC008 image:", imgs[0].shape, imgs[0].dtype, int(imgs[0].max()))
        for n, im in zip(names[:2], imgs[:2]):
            if im.ndim == 2 and im.dtype == np.uint16:
                save_pgm16("bbbc008_" + os.path.splitext(os.path.basename(n))[0], im,
                           "BBBC008 (Broad Bioimage Benchmark Collection), CC BY-NC-SA 3.0")

print("\n%-34s %6s %6s %6s %6s %8s %7s" % ("image", "W", "H", "min", "max", "levels", "cross"))
for r in rows:
    print("%-34s %6d %6d %6d %6d %8d %6.1f%%  %s" % (r[0], r[1], r[2], r[3], r[4], r[5], 100 * r[6], r[7]))
