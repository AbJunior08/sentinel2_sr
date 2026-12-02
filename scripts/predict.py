import os
import sys
import argparse
import numpy as np
import rasterio
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.dataset import normalize_s2
from src.model import GeoAttRRDBNet

def predict_geotiff(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model = GeoAttRRDBNet(
        in_nc=args.num_channels, out_nc=args.num_channels,
        nf=args.nf, nb=args.nb, gc=args.gc, scale=args.scale
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    bands = list(range(1, args.num_channels + 1))
    with rasterio.open(args.input_tif) as src:
        lr_raw = src.read(bands)
        profile = src.profile.copy()
        h, w = src.height, src.width

    lr_norm = normalize_s2(lr_raw, args.reflectance_scale)
    pad = args.pad
    lr_padded = np.pad(lr_norm, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")

    s = args.scale
    sr_full = np.zeros((args.num_channels, h * s, w * s), dtype=np.float32)
    unc_full = np.zeros((1, h * s, w * s), dtype=np.float32)

    ts = args.tile_size
    with torch.no_grad():
        for y in range(0, h, ts):
            for x in range(0, w, ts):
                y_end, x_end = min(y + ts, h), min(x + ts, w)
                patch = lr_padded[:, y:y_end + 2 * pad, x:x_end + 2 * pad]
                patch_t = torch.from_numpy(patch).unsqueeze(0).to(device)

                preds = []
                for k in range(4):
                    out_k = model(torch.rot90(patch_t, k, dims=[2, 3]))
                    preds.append(torch.rot90(out_k, -k, dims=[2, 3]))
                stack = torch.stack(preds, dim=0)
                mean_p = stack.mean(dim=0).squeeze(0).cpu().numpy()
                std_p = stack.std(dim=0).mean(dim=1).squeeze(0).cpu().numpy()

                # Crop reflection padding
                p_hr = pad * s
                valid_h, valid_w = (y_end - y) * s, (x_end - x) * s
                sr_full[:, y * s:y_end * s, x * s:x_end * s] = mean_p[:, p_hr:p_hr + valid_h, p_hr:p_hr + valid_w]
                unc_full[0, y * s:y_end * s, x * s:x_end * s] = std_p[p_hr:p_hr + valid_h, p_hr:p_hr + valid_w]

    # Save 16-bit 4-band SR GeoTIFF
    new_transform = profile["transform"] * profile["transform"].scale(1.0 / s, 1.0 / s)
    sr_profile = profile.copy()
    sr_profile.update(height=h * s, width=w * s, count=args.num_channels, dtype="uint16", transform=new_transform)
    sr_uint16 = np.clip(sr_full * args.reflectance_scale, 0, 65535).astype(np.uint16)

    os.makedirs(os.path.dirname(args.output_sr) or ".", exist_ok=True)
    with rasterio.open(args.output_sr, "w", **sr_profile) as dst:
        dst.write(sr_uint16)

    # Save Float32 Uncertainty GeoTIFF
    unc_profile = sr_profile.copy()
    unc_profile.update(count=1, dtype="float32")
    with rasterio.open(args.output_unc, "w", **unc_profile) as dst:
        dst.write(unc_full)

    print(f"Saved 4-band SR GeoTIFF: {args.output_sr} ({sr_uint16.shape})")
    print(f"Saved TTA Uncertainty GeoTIFF: {args.output_unc} (mean unc: {unc_full.mean():.5f})")

if __name__ == "__main__":
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input_tif", required=True)
    parser.add_argument("--output_sr", required=True)
    parser.add_argument("--output_unc", required=True)
    parser.add_argument("--tile_size", type=int, default=128)
    parser.add_argument("--pad", type=int, default=16)
    parser.add_argument("--scale", type=int, default=cfg.scale)
    parser.add_argument("--num_channels", type=int, default=cfg.num_channels)
    parser.add_argument("--reflectance_scale", type=float, default=cfg.reflectance_scale)
    parser.add_argument("--nf", type=int, default=cfg.nf)
    parser.add_argument("--gc", type=int, default=cfg.gc)
    parser.add_argument("--nb", type=int, default=cfg.num_rrdb_blocks)
    parser.add_argument("--device", default=cfg.device)
    predict_geotiff(parser.parse_args())