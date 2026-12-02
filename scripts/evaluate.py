import os
import sys
import csv
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.dataset import Sentinel2PairedDataset
from src.model import GeoAttRRDBNet
from src.metrics import calc_sr_metrics, calc_ndvi_metrics, calc_uncertainty_calibration

def predict_with_tta(model, lr_tensor):
    """4-way rotational TTA returning mean SR prediction and pixel-wise std uncertainty."""
    preds = []
    for k in range(4):
        rot_in = torch.rot90(lr_tensor, k, dims=[2, 3])
        rot_out = model(rot_in)
        preds.append(torch.rot90(rot_out, -k, dims=[2, 3]))
    stack = torch.stack(preds, dim=0)  # (4, 1, C, H, W)
    mean_sr = stack.mean(dim=0).squeeze(0).cpu().numpy()
    unc_map = stack.std(dim=0).mean(dim=1).squeeze(0).cpu().numpy()  # (H, W)
    return mean_sr, unc_map

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    ds = Sentinel2PairedDataset(
        args.test_lr, args.test_hr, scale=args.scale,
        num_channels=args.num_channels, reflectance_scale=args.reflectance_scale,
        is_train=False
    )

    model = GeoAttRRDBNet(
        in_nc=args.num_channels, out_nc=args.num_channels,
        nf=args.nf, nb=args.nb, gc=args.gc, scale=args.scale
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    bic_totals = {k: 0.0 for k in ["psnr", "ssim", "rmse", "sam", "ergas", "ndvi_rmse", "ndvi_r2"]}
    sr_totals = {k: 0.0 for k in ["psnr", "ssim", "rmse", "sam", "ergas", "ndvi_rmse", "ndvi_r2", "unc_r"]}

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Tile", "Bic_PSNR", "SR_PSNR", "PSNR_Gain", "Bic_SSIM", "SR_SSIM",
            "Bic_SAM", "SR_SAM", "Bic_ERGAS", "SR_ERGAS",
            "Bic_NDVI_R2", "SR_NDVI_R2", "SR_NDVI_RMSE", "TTA_Unc_Pearson_r"
        ])

        with torch.no_grad():
            for i in range(len(ds)):
                lr, hr = ds[i]
                tile_name = os.path.basename(ds.lr_files[i])
                lr_b = lr.unsqueeze(0).to(device)
                hr_np = hr.numpy()

                bic_np = F.interpolate(lr_b, scale_factor=args.scale, mode="bicubic", align_corners=False).squeeze(0).cpu().numpy()
                sr_np, unc_map = predict_with_tta(model, lr_b)

                bm = {**calc_sr_metrics(bic_np, hr_np, args.scale), **calc_ndvi_metrics(bic_np, hr_np)}
                sm = {**calc_sr_metrics(sr_np, hr_np, args.scale), **calc_ndvi_metrics(sr_np, hr_np)}
                sm["unc_r"] = calc_uncertainty_calibration(sr_np, hr_np, unc_map)

                for k in bic_totals: bic_totals[k] += bm[k]
                for k in sr_totals: sr_totals[k] += sm[k]

                writer.writerow([
                    tile_name, f"{bm['psnr']:.2f}", f"{sm['psnr']:.2f}", f"{sm['psnr']-bm['psnr']:+.2f}",
                    f"{bm['ssim']:.4f}", f"{sm['ssim']:.4f}", f"{bm['sam']:.2f}", f"{sm['sam']:.2f}",
                    f"{bm['ergas']:.2f}", f"{sm['ergas']:.2f}", f"{bm['ndvi_r2']:.4f}",
                    f"{sm['ndvi_r2']:.4f}", f"{sm['ndvi_rmse']:.4f}", f"{sm['unc_r']:.4f}"
                ])

    n = len(ds)
    print(f"\n=== Test Results ({n} Tiles) ===")
    print(f"Bicubic | PSNR: {bic_totals['psnr']/n:.2f} dB | SSIM: {bic_totals['ssim']/n:.4f} | "
          f"SAM: {bic_totals['sam']/n:.2f}° | ERGAS: {bic_totals['ergas']/n:.2f} | NDVI R2: {bic_totals['ndvi_r2']/n:.4f}")
    print(f"Ours    | PSNR: {sr_totals['psnr']/n:.2f} dB | SSIM: {sr_totals['ssim']/n:.4f} | "
          f"SAM: {sr_totals['sam']/n:.2f}° | ERGAS: {sr_totals['ergas']/n:.2f} | NDVI R2: {sr_totals['ndvi_r2']/n:.4f} "
          f"| Unc-Err r: {sr_totals['unc_r']/n:.4f}")
    print(f"Saved per-tile proof CSV to: {args.out_csv}")

if __name__ == "__main__":
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_lr", required=True)
    parser.add_argument("--test_hr", required=True)
    parser.add_argument("--out_csv", default="results/test_per_tile_proof.csv")
    parser.add_argument("--scale", type=int, default=cfg.scale)
    parser.add_argument("--num_channels", type=int, default=cfg.num_channels)
    parser.add_argument("--reflectance_scale", type=float, default=cfg.reflectance_scale)
    parser.add_argument("--nf", type=int, default=cfg.nf)
    parser.add_argument("--gc", type=int, default=cfg.gc)
    parser.add_argument("--nb", type=int, default=cfg.num_rrdb_blocks)
    parser.add_argument("--device", default=cfg.device)
    evaluate(parser.parse_args())