"""Generate the benchmark images in cuda/data/ (not committed; rerun this script to recreate them).

- grace_hopper.ppm      512x600 RGB photo (matplotlib sample), the photo used in research/ and the proposal.
- grace_hopper_x4.ppm   same photo upscaled 4x (Lanczos), 2048x2400: big enough for GPU timing, but smoother
                        than a real photo of that size (fewer small peaks, longer flat-ish slopes).
- fractal_2048.pgm      native 16-bit 1/f noise (amplitude ~ 1/f, like natural images), 2048x2048.
- fractal_4096.pgm      same, 4096x4096 (16.8 MPix).
The driver converts PPM with the paper's protocol (L = 0.2126 R + 0.7152 G + 0.0722 B; 16-bit = L * 257).
"""
import os
import sys

import numpy as np
from matplotlib import cbook
from PIL import Image

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(out, exist_ok=True)


def save_ppm(path, rgb):
    h, w, _ = rgb.shape
    with open(path, "wb") as fh:
        fh.write(b"P6\n%d %d\n255\n" % (w, h))
        fh.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def save_pgm16(path, img):
    h, w = img.shape
    with open(path, "wb") as fh:
        fh.write(b"P5\n%d %d\n65535\n" % (w, h))
        fh.write(img.astype(">u2").tobytes())  # PGM is big-endian


def fractal(n, seed, beta=1.0):
    """Gaussian noise with amplitude spectrum 1/f^beta, scaled to the full 16-bit range."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spec = (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape)) / f**beta
    spec[0, 0] = 0
    img = np.fft.irfft2(spec, s=(n, n))
    img = (img - img.min()) / (img.max() - img.min())
    return np.round(img * 65535).astype(np.uint16)


photo = Image.open(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)).convert("RGB")
save_ppm(os.path.join(out, "grace_hopper.ppm"), np.asarray(photo))
big = photo.resize((photo.width * 4, photo.height * 4), Image.LANCZOS)
save_ppm(os.path.join(out, "grace_hopper_x4.ppm"), np.asarray(big))
save_pgm16(os.path.join(out, "fractal_2048.pgm"), fractal(2048, seed=1))
save_pgm16(os.path.join(out, "fractal_4096.pgm"), fractal(4096, seed=2))
for name in sorted(os.listdir(out)):
    print(name, os.path.getsize(os.path.join(out, name)) // 1024, "KB")
