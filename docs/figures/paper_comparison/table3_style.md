# Table 3 style: 8-bit vs 16-bit throughput (MPix/s, kernel time, mean of the timed runs)

Paper (Desktop 1, GTX 1650, 16-bit = luminance of RGB test images, Table 3):

| Image | Base (8b) | Base (16b) | Halo (16b) | 16-bit penalty (Base) |
|---|---:|---:|---:|---:|
| Satellite | 804 | 29.7 | 47.9 | 27x slower |
| Ancient Map | 588 | 18.4 | 29.6 | 32x slower |
| Medical | 539 | 15.7 | 26.7 | 34x slower |

This work (Desktop-RTX5060; 8-bit = authors' kernels on f >> 8 of the same image):

| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2_dhahran_b8a | 3059 | 6418 | 795 | 503 | **2423** | 3.05x | 3.8x | 2.65x |
| ct_liver_mosaic8x8 | 2682 | 7694 | 1075 | 578 | **2247** | 2.09x | 2.5x | 3.42x |
| photo16_big_building | 2607 | 3774 | 213 | 214 | **879** | 4.12x | 12.2x | 4.29x |
| ct_liver_slice | 761 | 626 | 370 | 263 | **579** | 1.57x | 2.1x | 1.32x |
| mr_head_mosaic8x8 | 2635 | 7255 | 1550 | 713 | **2807** | 1.81x | 1.7x | 2.58x |
| mr_head_slice | 230 | 222 | 186 | 202 | **554** | 2.97x | 1.2x | 0.42x |
| photo16_artificial | 2306 | 4074 | 209 | 256 | **1118** | 5.35x | 11.0x | 3.64x |
| photo16_big_tree | 2548 | 3703 | 246 | 232 | **941** | 3.83x | 10.4x | 3.94x |
| photo16_bridge | 2317 | 3118 | 182 | 196 | **879** | 4.82x | 12.7x | 3.55x |
| photo16_cathedral | 2143 | 3264 | 252 | 241 | **844** | 3.35x | 8.5x | 3.87x |
| photo16_deer | 2386 | 3425 | 144 | 199 | **1000** | 6.94x | 16.6x | 3.43x |
| photo16_fireworks | 2370 | 4336 | 380 | 311 | **1472** | 3.88x | 6.2x | 2.95x |
| photo16_flower_foveon | 2777 | 3506 | 273 | 253 | **793** | 2.91x | 10.2x | 4.42x |
| photo16_hdr | 3166 | 4335 | 363 | 291 | **1016** | 2.80x | 8.7x | 4.27x |
| photo16_leaves_iso_1600 | 1836 | 2278 | 156 | 175 | **699** | 4.48x | 11.8x | 3.26x |
| photo16_leaves_iso_200 | 1939 | 2470 | 176 | 192 | **739** | 4.20x | 11.0x | 3.34x |
| photo16_nightshot_iso_100 | 2819 | 3877 | 319 | 284 | **1103** | 3.45x | 8.8x | 3.51x |
| photo16_nightshot_iso_1600 | 2367 | 3321 | 183 | 220 | **1046** | 5.73x | 13.0x | 3.17x |
| photo16_spider_web | 3168 | 4610 | 270 | 208 | **1035** | 3.83x | 11.7x | 4.45x |
| photo16_zone_plate | 1248 | 1601 | 316 | 291 | **1123** | 3.55x | 3.9x | 1.43x |
| s2_alps_b8a | 2594 | 6817 | 1051 | 592 | **4730** | 4.50x | 2.5x | 1.44x |

| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|
| Medical (CT, MRI) | 2.05x | 1.8x | 1.48x |
| Satellite (Sentinel-2) | 3.70x | 3.1x | 1.95x |
| Photos (native 16-bit) | 4.13x | 10.6x | 3.69x |
| All 21 images | 3.55x | 6.4x | 2.79x |

This work (JRCAI-A100; 8-bit = authors' kernels on f >> 8 of the same image):

| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2_dhahran_b8a | 5243 | 10349 | 1778 | 702 | **3344** | 1.88x | 2.9x | 3.09x |
| ct_liver_mosaic8x8 | 4659 | 13020 | 2002 | 760 | **3353** | 1.67x | 2.3x | 3.88x |
| photo16_big_building | 4852 | 6044 | 430 | 379 | **1214** | 2.82x | 11.3x | 4.98x |
| ct_liver_slice | 1188 | 812 | 276 | 213 | **417** | 1.51x | 4.3x | 2.85x |
| mr_head_mosaic8x8 | 3711 | 11444 | 2914 | 755 | **4334** | 1.49x | 1.3x | 2.64x |
| mr_head_slice | 438 | 554 | 201 | 179 | **363** | 1.81x | 2.2x | 1.53x |
| photo16_artificial | 3188 | 4615 | 215 | 308 | **937** | 4.35x | 14.8x | 4.92x |
| photo16_big_tree | 4408 | 7166 | 513 | 406 | **1265** | 2.46x | 8.6x | 5.66x |
| photo16_bridge | 3853 | 4676 | 320 | 265 | **813** | 2.54x | 12.0x | 5.75x |
| photo16_cathedral | 3675 | 4252 | 360 | 337 | **979** | 2.72x | 10.2x | 4.34x |
| photo16_deer | 3833 | 5309 | 284 | 314 | **1131** | 3.98x | 13.5x | 4.69x |
| photo16_fireworks | 3944 | 5412 | 400 | 405 | **1644** | 4.11x | 9.9x | 3.29x |
| photo16_flower_foveon | 3717 | 3867 | 204 | 270 | **482** | 2.36x | 18.2x | 8.02x |
| photo16_hdr | 5105 | 5568 | 342 | 333 | **1070** | 3.13x | 14.9x | 5.20x |
| photo16_leaves_iso_1600 | 3114 | 3406 | 275 | 302 | **790** | 2.87x | 11.3x | 4.31x |
| photo16_leaves_iso_200 | 3294 | 3613 | 250 | 311 | **785** | 3.14x | 13.2x | 4.60x |
| photo16_nightshot_iso_100 | 4501 | 5526 | 365 | 359 | **1246** | 3.41x | 12.3x | 4.43x |
| photo16_nightshot_iso_1600 | 3762 | 4771 | 342 | 332 | **1036** | 3.03x | 11.0x | 4.60x |
| photo16_spider_web | 5458 | 7123 | 267 | 213 | **326** | 1.22x | 20.4x | 21.86x |
| photo16_zone_plate | 1935 | 2291 | 431 | 426 | **1506** | 3.49x | 4.5x | 1.52x |
| s2_alps_b8a | 4371 | 9872 | 2327 | 786 | **4283** | 1.84x | 1.9x | 2.30x |

| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|
| Medical (CT, MRI) | 1.61x | 2.3x | 2.58x |
| Satellite (Sentinel-2) | 1.86x | 2.4x | 2.67x |
| Photos (native 16-bit) | 2.89x | 12.6x | 5.44x |
| All 21 images | 2.50x | 7.4x | 4.15x |

This work (JRCAI-A4500; 8-bit = authors' kernels on f >> 8 of the same image):

| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2_dhahran_b8a | 3384 | 5907 | 976 | 696 | **1433** | 1.47x | 3.5x | 4.12x |
| ct_liver_mosaic8x8 | 2931 | 6535 | 1249 | 781 | **1989** | 1.59x | 2.3x | 3.29x |
| photo16_big_building | 3103 | 4346 | 222 | 237 | **614** | 2.77x | 14.0x | 7.07x |
| ct_liver_slice | 1195 | 1039 | 348 | 326 | **522** | 1.50x | 3.4x | 2.29x |
| mr_head_mosaic8x8 | 2718 | 5749 | 1775 | 990 | **2454** | 1.38x | 1.5x | 2.34x |
| mr_head_slice | 509 | 655 | 277 | 271 | **507** | 1.83x | 1.8x | 1.29x |
| photo16_artificial | 2376 | 4070 | 218 | 315 | **1005** | 4.60x | 10.9x | 4.05x |
| photo16_big_tree | 2984 | 4455 | 238 | 248 | **640** | 2.69x | 12.5x | 6.97x |
| photo16_bridge | 2545 | 3842 | 179 | 203 | **628** | 3.51x | 14.2x | 6.12x |
| photo16_cathedral | 2606 | 3419 | 251 | 261 | **678** | 2.70x | 10.4x | 5.04x |
| photo16_deer | 2755 | 4171 | 165 | 225 | **762** | 4.62x | 16.7x | 5.48x |
| photo16_fireworks | 2827 | 4556 | 406 | 388 | **1236** | 3.05x | 7.0x | 3.69x |
| photo16_flower_foveon | 3085 | 3825 | 235 | 271 | **478** | 2.04x | 13.1x | 8.00x |
| photo16_hdr | 3401 | 4218 | 322 | 333 | **785** | 2.44x | 10.6x | 5.37x |
| photo16_leaves_iso_1600 | 2139 | 2881 | 158 | 212 | **582** | 3.69x | 13.6x | 4.95x |
| photo16_leaves_iso_200 | 2229 | 3057 | 185 | 232 | **603** | 3.25x | 12.0x | 5.07x |
| photo16_nightshot_iso_100 | 3176 | 4426 | 346 | 343 | **869** | 2.51x | 9.2x | 5.09x |
| photo16_nightshot_iso_1600 | 2722 | 3723 | 200 | 250 | **744** | 3.72x | 13.6x | 5.01x |
| photo16_spider_web | 3610 | 4937 | 250 | 228 | **710** | 2.84x | 14.5x | 6.96x |
| photo16_zone_plate | 1418 | 1812 | 333 | 343 | **949** | 2.85x | 4.3x | 1.91x |
| s2_alps_b8a | 3056 | 5882 | 1380 | 859 | **1717** | 1.24x | 2.2x | 3.43x |

| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|
| Medical (CT, MRI) | 1.57x | 2.2x | 2.18x |
| Satellite (Sentinel-2) | 1.35x | 2.8x | 3.76x |
| Photos (native 16-bit) | 3.09x | 12.0x | 5.51x |
| All 21 images | 2.50x | 7.2x | 4.24x |

This work (JRCAI-A5000; 8-bit = authors' kernels on f >> 8 of the same image):

| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2_dhahran_b8a | 4119 | 10808 | 1119 | 609 | **2677** | 2.39x | 3.7x | 4.04x |
| ct_liver_mosaic8x8 | 3442 | 12399 | 1419 | 666 | **2795** | 1.97x | 2.4x | 4.44x |
| photo16_big_building | 3434 | 5534 | 265 | 255 | **825** | 3.11x | 12.9x | 6.71x |
| ct_liver_slice | 1673 | 1109 | 391 | 293 | **551** | 1.41x | 4.3x | 3.03x |
| mr_head_mosaic8x8 | 3700 | 11194 | 1969 | 771 | **4028** | 2.05x | 1.9x | 2.78x |
| mr_head_slice | 619 | 813 | 284 | 243 | **576** | 2.03x | 2.2x | 1.41x |
| photo16_artificial | 2754 | 5142 | 219 | 300 | **1167** | 5.33x | 12.6x | 4.41x |
| photo16_big_tree | 3499 | 6125 | 286 | 265 | **837** | 2.92x | 12.2x | 7.32x |
| photo16_bridge | 2982 | 4381 | 204 | 213 | **714** | 3.50x | 14.6x | 6.14x |
| photo16_cathedral | 3033 | 4104 | 266 | 257 | **825** | 3.10x | 11.4x | 4.97x |
| photo16_deer | 3265 | 5019 | 187 | 232 | **934** | 5.00x | 17.5x | 5.37x |
| photo16_fireworks | 3311 | 5897 | 411 | 374 | **1520** | 3.70x | 8.1x | 3.88x |
| photo16_flower_foveon | 3980 | 5377 | 267 | 263 | **553** | 2.07x | 14.9x | 9.72x |
| photo16_hdr | 4023 | 5617 | 330 | 323 | **935** | 2.83x | 12.2x | 6.01x |
| photo16_leaves_iso_1600 | 2492 | 3158 | 180 | 223 | **707** | 3.94x | 13.9x | 4.46x |
| photo16_leaves_iso_200 | 2594 | 3347 | 202 | 241 | **700** | 3.47x | 12.9x | 4.78x |
| photo16_nightshot_iso_100 | 3699 | 5748 | 369 | 330 | **1057** | 2.86x | 10.0x | 5.44x |
| photo16_nightshot_iso_1600 | 3194 | 4609 | 233 | 257 | **855** | 3.68x | 13.7x | 5.39x |
| photo16_spider_web | 4197 | 6869 | 269 | 220 | **727** | 2.70x | 15.6x | 9.45x |
| photo16_zone_plate | 1672 | 2129 | 374 | 336 | **1168** | 3.12x | 4.5x | 1.82x |
| s2_alps_b8a | 3462 | 10843 | 1565 | 707 | **3727** | 2.38x | 2.2x | 2.91x |

| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|
| Medical (CT, MRI) | 1.84x | 2.6x | 2.70x |
| Satellite (Sentinel-2) | 2.39x | 2.9x | 3.43x |
| Photos (native 16-bit) | 3.35x | 12.8x | 5.79x |
| All 21 images | 2.88x | 7.8x | 4.51x |

This work (JRCAI-A6000; 8-bit = authors' kernels on f >> 8 of the same image):

| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2_dhahran_b8a | 5427 | 11746 | 1306 | 1068 | **2599** | 1.99x | 4.2x | 4.52x |
| ct_liver_mosaic8x8 | 4652 | 13332 | 1642 | 1213 | **3151** | 1.92x | 2.8x | 4.23x |
| photo16_big_building | 4641 | 6201 | 297 | 349 | **874** | 2.94x | 15.6x | 7.10x |
| ct_liver_slice | 1567 | 1086 | 389 | 354 | **572** | 1.47x | 4.0x | 2.74x |
| mr_head_mosaic8x8 | 4322 | 12070 | 2551 | 1627 | **4487** | 1.76x | 1.7x | 2.69x |
| mr_head_slice | 576 | 739 | 274 | 275 | **547** | 1.99x | 2.1x | 1.35x |
| photo16_artificial | 3552 | 5838 | 241 | 388 | **1123** | 4.66x | 14.7x | 5.20x |
| photo16_big_tree | 4639 | 7391 | 320 | 357 | **895** | 2.79x | 14.5x | 8.25x |
| photo16_bridge | 3872 | 5408 | 230 | 263 | **702** | 3.05x | 16.8x | 7.70x |
| photo16_cathedral | 3859 | 4860 | 284 | 337 | **771** | 2.71x | 13.6x | 6.30x |
| photo16_deer | 4256 | 6256 | 212 | 299 | **955** | 4.50x | 20.1x | 6.55x |
| photo16_fireworks | 4326 | 6848 | 489 | 520 | **1525** | 3.12x | 8.8x | 4.49x |
| photo16_flower_foveon | 4701 | 5430 | 259 | 330 | **499** | 1.92x | 18.1x | 10.87x |
| photo16_hdr | 5247 | 6691 | 351 | 407 | **918** | 2.61x | 14.9x | 7.29x |
| photo16_leaves_iso_1600 | 3166 | 3768 | 191 | 284 | **683** | 3.57x | 16.5x | 5.52x |
| photo16_leaves_iso_200 | 3328 | 4051 | 226 | 300 | **700** | 3.10x | 14.7x | 5.78x |
| photo16_nightshot_iso_100 | 4699 | 6743 | 389 | 421 | **1084** | 2.79x | 12.1x | 6.22x |
| photo16_nightshot_iso_1600 | 4011 | 5515 | 272 | 329 | **871** | 3.20x | 14.7x | 6.33x |
| photo16_spider_web | 5504 | 8371 | 287 | 251 | **688** | 2.40x | 19.2x | 12.17x |
| photo16_zone_plate | 2071 | 2468 | 408 | 465 | **1186** | 2.91x | 5.1x | 2.08x |
| s2_alps_b8a | 4685 | 11409 | 1898 | 1401 | **3535** | 1.86x | 2.5x | 3.23x |

| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|
| Medical (CT, MRI) | 1.77x | 2.5x | 2.55x |
| Satellite (Sentinel-2) | 1.93x | 3.2x | 3.82x |
| Photos (native 16-bit) | 3.02x | 15.0x | 6.87x |
| All 21 images | 2.61x | 8.8x | 5.08x |

This work (JRCAI-RTX3090; 8-bit = authors' kernels on f >> 8 of the same image):

| Image | Base (8b) | 1D-opt (8b) | Base (16b) | Halo (16b) | **Ours best (16b)** | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2_dhahran_b8a | 5007 | 13711 | 1361 | 1092 | **2811** | 2.07x | 3.7x | 4.88x |
| ct_liver_mosaic8x8 | 4336 | 13231 | 1568 | 1246 | **3222** | 2.05x | 2.8x | 4.11x |
| photo16_big_building | 4277 | 7904 | 313 | 362 | **907** | 2.90x | 13.7x | 8.71x |
| ct_liver_slice | 1581 | 1123 | 405 | 371 | **563** | 1.39x | 3.9x | 2.81x |
| mr_head_mosaic8x8 | 4079 | 11788 | 2405 | 1564 | **4279** | 1.78x | 1.7x | 2.76x |
| mr_head_slice | 602 | 764 | 287 | 287 | **564** | 1.96x | 2.1x | 1.36x |
| photo16_artificial | 3329 | 5489 | 240 | 405 | **1255** | 5.23x | 13.9x | 4.37x |
| photo16_big_tree | 4355 | 7660 | 337 | 371 | **929** | 2.76x | 12.9x | 8.24x |
| photo16_bridge | 3639 | 5139 | 234 | 272 | **743** | 3.18x | 15.6x | 6.91x |
| photo16_cathedral | 3656 | 4670 | 279 | 374 | **827** | 2.97x | 13.1x | 5.65x |
| photo16_deer | 4007 | 5955 | 214 | 311 | **983** | 4.60x | 18.8x | 6.06x |
| photo16_fireworks | 4046 | 6634 | 436 | 543 | **1582** | 3.63x | 9.3x | 4.19x |
| photo16_flower_foveon | 4800 | 5931 | 270 | 343 | **543** | 2.01x | 17.8x | 10.92x |
| photo16_hdr | 4911 | 6360 | 351 | 423 | **945** | 2.70x | 14.0x | 6.73x |
| photo16_leaves_iso_1600 | 2999 | 3542 | 197 | 293 | **759** | 3.85x | 15.2x | 4.67x |
| photo16_leaves_iso_200 | 3147 | 3830 | 236 | 315 | **717** | 3.04x | 13.3x | 5.34x |
| photo16_nightshot_iso_100 | 4450 | 6493 | 395 | 433 | **1084** | 2.75x | 11.3x | 5.99x |
| photo16_nightshot_iso_1600 | 3806 | 5247 | 264 | 349 | **899** | 3.40x | 14.4x | 5.84x |
| photo16_spider_web | 5183 | 7984 | 294 | 264 | **721** | 2.45x | 17.6x | 11.08x |
| photo16_zone_plate | 1974 | 2365 | 407 | 485 | **1224** | 3.01x | 4.9x | 1.93x |
| s2_alps_b8a | 4344 | 13234 | 1963 | 1430 | **4322** | 2.20x | 2.2x | 3.06x |

| Class (geometric mean over images) | ours / Base (16b) | 16-bit penalty: authors' Base | 16-bit penalty: ours vs best 8b |
|---|---:|---:|---:|
| Medical (CT, MRI) | 1.78x | 2.5x | 2.56x |
| Satellite (Sentinel-2) | 2.13x | 2.9x | 3.86x |
| Photos (native 16-bit) | 3.15x | 14.1x | 6.46x |
| All 21 images | 2.72x | 8.3x | 4.87x |

Penalty = time on 16 bits / time on 8 bits of the same image (paper: "about 30 times slower").
Caution: on CT, MRI and Sentinel-2, f >> 8 keeps only 1-61 levels, so the 8-bit reference is nearly flat
and the penalty there overstates the bit-depth cost (true-content MRI: 1.12x on 2026-10-14).
