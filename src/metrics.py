import math
import numpy as np
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as ssim

def calc_sr_metrics(pred: np.ndarray, target: np.ndarray, scale: int = 4) -> dict:
    """pred, target: (C, H, W) float32 in [0, 1] with bands [B2, B3, B4, B8]."""
    pred = np.clip(pred, 0.0, 1.0)
    target = np.clip(target, 0.0, 1.0)

    mse = float(np.mean((pred - target) ** 2))
    rmse = math.sqrt(mse)
    psnr = 100.0 if mse == 0 else 20.0 * math.log10(1.0 / rmse)
    ssim_val = float(ssim(pred.transpose(1, 2, 0), target.transpose(1, 2, 0), data_range=1.0, channel_axis=2))

    # Spectral Angle Mapper (degrees) across all 4 bands
    dot = np.sum(pred * target, axis=0)
    norm = np.linalg.norm(pred, axis=0) * np.linalg.norm(target, axis=0) + 1e-8
    sam = float(np.mean(np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0)))))

    # ERGAS
    ergas_terms = [
        np.mean((pred[c] - target[c]) ** 2) / (np.mean(target[c]) ** 2 + 1e-8)
        for c in range(pred.shape[0])
    ]
    ergas = float((100.0 / scale) * math.sqrt(np.mean(ergas_terms)))

    return {"psnr": psnr, "ssim": ssim_val, "rmse": rmse, "sam": sam, "ergas": ergas}

def calc_ndvi_metrics(pred: np.ndarray, target: np.ndarray, red_idx: int = 0, nir_idx: int = 3) -> dict:
    """Computes NDVI RMSE and R^2 using Band 0 (Red / B4) and Band 3 (NIR / B8)."""
    pred_ndvi = (pred[nir_idx] - pred[red_idx]) / (pred[nir_idx] + pred[red_idx] + 1e-8)
    true_ndvi = (target[nir_idx] - target[red_idx]) / (target[nir_idx] + target[red_idx] + 1e-8)

    ndvi_rmse = float(np.sqrt(np.mean((pred_ndvi - true_ndvi) ** 2)))
    ss_res = np.sum((true_ndvi - pred_ndvi) ** 2)
    ss_tot = np.sum((true_ndvi - np.mean(true_ndvi)) ** 2) + 1e-8
    ndvi_r2 = float(1.0 - (ss_res / ss_tot))

    return {"ndvi_rmse": ndvi_rmse, "ndvi_r2": ndvi_r2}

def calc_uncertainty_calibration(pred: np.ndarray, target: np.ndarray, unc_map: np.ndarray) -> float:
    """Pearson correlation (r) between TTA uncertainty map and true pixel-wise absolute error."""
    abs_err = np.mean(np.abs(pred - target), axis=0).ravel()
    unc_flat = unc_map.ravel()
    if np.std(abs_err) < 1e-8 or np.std(unc_flat) < 1e-8:
        return 0.0
    r, _ = pearsonr(unc_flat, abs_err)
    return float(r)