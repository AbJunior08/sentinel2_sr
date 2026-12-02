# 4-Band Sentinel-2 Super-Resolution (10m → 2.5m) with Physical Consistency & Uncertainty Quantification

A scientifically verifiable 4× Super-Resolution pipeline for 16-bit Sentinel-2 L2A multispectral imagery (**B4 Red, B3 Green, B2 Blue, B8 NIR**), built on an 8.79M-parameter **GeoAtt-RRDBNet** with **Physical Downsampling Consistency Loss**, downstream **NDVI validation**, and **4-way TTA epistemic uncertainty mapping**.

![4-Band Sentinel-2 Visual Proof](assets/visual_proof_spain_crops_0024.png)

---

## Key Features
* **True 16-bit 4-Band Multispectral Pipeline:** Operates directly on 16-bit Sentinel-2 L2A surface reflectance (`B4, B3, B2, B8 NIR`) scaled by `1/10000.0`.
* **Anti-Hallucination Objective:** Combines pixel-wise $L_1$, **Spectral Angle Mapper (SAM)** loss, and **Physical Downsampling Consistency Loss** ($\Vert{}\mathcal{D}_{4\times}(\hat{Y}) - X_{\text{LR}}\Vert{}_1$) so 2.5m outputs remain radiometrically consistent with the original 10m sensor observation.
* **Real Cross-Sensor Benchmark:** Trained and evaluated on zero-leakage splits of **ESA `opensr-test`** (`spain_urban`, `spain_crops`, `spot` — 39 train / 8 val / 10 test paired GeoTIFFs).
* **GIS-Ready Inference:** Reflection-padded (`pad=16`) tiled inference preserving exact CRS and updating affine geotransforms (`10m → 2.5m`), exporting both 16-bit 4-band SR GeoTIFFs and float32 TTA uncertainty maps.

---

## Quantitative Results (10 Held-Out Test Tiles)

Evaluated on unseen `spain_urban`, `spain_crops`, and `spot` test tiles (full per-tile breakdown in [`results/s2_test_per_tile_proof.csv`](results/s2_test_per_tile_proof.csv)):

| Method | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | ERGAS ↓ | NDVI $R^2$ ↑ | TTA Unc-Error $r$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic (10m → 2.5m) | 31.18 | **0.7754** | 2.39° | 4.00 | 0.4180 | — |
| **GeoAtt-RRDBNet (Ours)** | **31.51** | 0.7729 | **2.15°** | **3.87** | **0.5573** | **0.2669** |

* **+0.33 dB PSNR**, **-0.24° SAM**, and **+33.3% relative improvement in NDVI $R^2$** (`0.4180 → 0.5573`) over Bicubic.
* **Calibrated Uncertainty:** Positive pixel-wise Pearson correlation ($r = 0.2669$) between 4-way TTA standard deviation and true absolute error.

---

## Repository Structure
```text
sentinel2_sr/
├── src/
│   ├── config.py        # 4-band Sentinel-2 hyperparameters
│   ├── dataset.py       # 16-bit windowed GeoTIFF loader + augmentations
│   ├── model.py         # 4-channel GeoAtt-RRDBNet (8.79M params)
│   ├── losses.py        # L1 + SAM + Physical Downsampling Consistency
│   └── metrics.py       # PSNR, SSIM, RMSE, SAM, ERGAS, NDVI R², TTA Calibration
├── scripts/
│   ├── train.py         # End-to-end training with CSV logging
│   ├── evaluate.py      # Held-out test evaluation + per-tile CSV export
│   └── predict.py       # Seamless reflection-padded GeoTIFF + uncertainty export
├── assets/              # 300 DPI RGB + NDVI + TTA uncertainty visual proofs
└── results/             # Training logs and per-tile quantitative proofs