# Real test images (downloaded 2026-10-09)

The files live in `cuda/data/real/` (not committed: size and licences). Recreate them with the URLs below, then
`python cuda/tools/prepare_real_images.py cuda/data/real`, which writes 16-bit PGM files for `maxtree_bench`.
Values are kept as stored (no contrast stretch).

| Genre | Source | Licence | Files we make |
|---|---|---|---|
| CT (abdomen/liver), 3D | Medical Segmentation Decathlon, Task03 liver_100, via 3D Slicer sample data `CTLiver`: `https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/e16eae0ae6fefa858c5c11e58f0f1bb81834d81b7102e021571056324ef6f37e` | CC-BY-SA 4.0 | middle slice; 8x8 mosaic of 64 slices |
| MRI (head), 3D | 3D Slicer sample data `MRHead`: `https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93` | donated "to be used without any restrictions" | middle slice; mosaic |
| Satellite (desert coast, Dhahran area) | Sentinel-2 L2A `S2C_39RUJ_20260930_0_L2A`, band B8A (NIR, 20 m), `https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/39/R/UJ/2026/9/S2C_39RUJ_20260930_0_L2A/B8A.tif` (found via the Earth Search STAC API) | Copernicus free and open; credit "Contains modified Copernicus Sentinel data 2026" | full 5490x5490 band |
| Satellite (Alps) | Sentinel-2 L2A `S2C_32TLS_20260927_0_L2A`, band B8A, same bucket path pattern (`32/T/LS/2026/9/...`) | same | full band |
| Photos, native 16-bit, many genres | imagecompression.info "Gray 16 bit" set, `http://imagecompression.info/test_images/gray16bit.zip`: architecture, trees, cathedral, film scans, fireworks, HDR, night shots at ISO 100/1600, spider web, ray-traced, zone plate (up to 7216x5412) | free redistribution; (c) respective owners; do not sell; mark altered versions; keep the notice | one PGM per photo |
| Microscopy (cells) | BBBC008, Broad Bioimage Benchmark Collection, `https://data.broadinstitute.org/bbbc/BBBC008/BBBC008_v1_images.zip` | CC BY-NC-SA 3.0 | two images if 16-bit |

Notes
- Medical data is anonymized public research data; still, keep it out of the repo and out of any public artifact.
- If results from these images go into the report, cite the sources above.
