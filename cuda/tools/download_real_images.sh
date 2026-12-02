#!/usr/bin/env bash
# Download the sources of the 21 real 16-bit benchmark images (public URLs, see cuda/REAL_IMAGES.md for licences),
# then build the 16-bit PGM files with prepare_real_images.py.
#   bash cuda/tools/download_real_images.sh            # from the repository root; about 640 MB of downloads
# Result: cuda/data/real/*.pgm (21 files, 1.1 GB; git-ignored). The two Slicer volumes are checked by SHA-256.
# Medical images are anonymized public research data; keep them out of git and of any public artifact.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=cuda/data/real/downloads
mkdir -p "$D/slicer" "$D/sentinel2" "$D/imagecompression"
get() { [ -s "$2" ] && { echo "have $2"; return; }; echo "get  $2"; curl -fL --retry 3 -o "$2" "$1"; }
SL=https://github.com/Slicer/SlicerTestingData/releases/download/SHA256
get "$SL/e16eae0ae6fefa858c5c11e58f0f1bb81834d81b7102e021571056324ef6f37e" "$D/slicer/CTLiver.nrrd"
get "$SL/cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93" "$D/slicer/MR-head.nrrd"
S2=https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs
get "$S2/39/R/UJ/2026/9/S2C_39RUJ_20260930_0_L2A/B8A.tif" "$D/sentinel2/S2C_39RUJ_20260930_B8A.tif"
get "$S2/32/T/LS/2026/9/S2C_32TLS_20260927_0_L2A/B8A.tif" "$D/sentinel2/S2C_32TLS_20260927_B8A.tif"
get "http://imagecompression.info/test_images/gray16bit.zip" "$D/imagecompression/gray16bit.zip"
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
[ "$(sha "$D/slicer/CTLiver.nrrd")" = e16eae0ae6fefa858c5c11e58f0f1bb81834d81b7102e021571056324ef6f37e ] || { echo "CTLiver checksum mismatch"; exit 1; }
[ "$(sha "$D/slicer/MR-head.nrrd")" = cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93 ] || { echo "MR-head checksum mismatch"; exit 1; }
PY=${PYTHON:-python3}   # needs numpy and tifffile
"$PY" cuda/tools/prepare_real_images.py cuda/data/real
echo "images: $(ls cuda/data/real/*.pgm | wc -l) (expected 21); compare sizes and levels with cuda/results/real_features.csv"
