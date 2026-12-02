import os
import sys
import csv
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow imports from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.dataset import Sentinel2PairedDataset
from src.model import GeoAttRRDBNet
from src.losses import PhysicalSpectralSpatialLoss
from src.metrics import calc_sr_metrics, calc_ndvi_metrics

def train(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    train_ds = Sentinel2PairedDataset(
        args.train_lr, args.train_hr, scale=args.scale,
        patch_size=args.patch_size, num_channels=args.num_channels,
        reflectance_scale=args.reflectance_scale, is_train=True, repeat=args.repeat
    )
    val_ds = Sentinel2PairedDataset(
        args.val_lr, args.val_hr, scale=args.scale,
        patch_size=args.patch_size, num_channels=args.num_channels,
        reflectance_scale=args.reflectance_scale, is_train=False
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model = GeoAttRRDBNet(
        in_nc=args.num_channels, out_nc=args.num_channels,
        nf=args.nf, nb=args.nb, gc=args.gc, scale=args.scale
    ).to(device)

    criterion = PhysicalSpectralSpatialLoss(
        scale=args.scale, l1_weight=1.0,
        sam_weight=args.sam_weight, cons_weight=args.cons_weight
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    log_path = os.path.join(args.out_dir, "train_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "l1", "sam", "cons", "val_psnr", "val_ssim", "val_ndvi_r2"])

    best_psnr = 0.0
    print(f"Training 4-band GeoAtt-RRDBNet on {device} | Train patches/epoch: {len(train_ds)} | Val tiles: {len(val_ds)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_l1, ep_sam, ep_cons = 0.0, 0.0, 0.0, 0.0

        for lr_img, hr_img in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            optimizer.zero_grad()
            sr_img = model(lr_img)
            loss, parts = criterion(sr_img, hr_img, lr_img)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss += loss.item()
            ep_l1 += parts["l1"]
            ep_sam += parts["sam"]
            ep_cons += parts["cons"]

        scheduler.step()
        n = len(train_loader)

        # Validation
        model.eval()
        val_psnr, val_ssim, val_ndvi_r2 = 0.0, 0.0, 0.0
        with torch.no_grad():
            for lr_img, hr_img in val_loader:
                sr_np = model(lr_img.to(device)).squeeze(0).cpu().numpy()
                hr_np = hr_img.squeeze(0).numpy()
                m = calc_sr_metrics(sr_np, hr_np, args.scale)
                nm = calc_ndvi_metrics(sr_np, hr_np)
                val_psnr += m["psnr"]
                val_ssim += m["ssim"]
                val_ndvi_r2 += nm["ndvi_r2"]

        val_psnr /= len(val_loader)
        val_ssim /= len(val_loader)
        val_ndvi_r2 /= len(val_loader)

        print(f"Epoch {epoch:02d} | Loss: {ep_loss/n:.4f} (L1: {ep_l1/n:.4f}, SAM: {ep_sam/n:.4f}, Cons: {ep_cons/n:.4f}) "
              f"| Val PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | NDVI R2: {val_ndvi_r2:.4f}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{ep_loss/n:.5f}", f"{ep_l1/n:.5f}", f"{ep_sam/n:.5f}",
                                    f"{ep_cons/n:.5f}", f"{val_psnr:.3f}", f"{val_ssim:.4f}", f"{val_ndvi_r2:.4f}"])

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pth"))

    print(f"Training complete. Best Val PSNR: {best_psnr:.2f} dB")

if __name__ == "__main__":
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_lr", required=True)
    parser.add_argument("--train_hr", required=True)
    parser.add_argument("--val_lr", required=True)
    parser.add_argument("--val_hr", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--scale", type=int, default=cfg.scale)
    parser.add_argument("--patch_size", type=int, default=cfg.patch_size)
    parser.add_argument("--num_channels", type=int, default=cfg.num_channels)
    parser.add_argument("--reflectance_scale", type=float, default=cfg.reflectance_scale)
    parser.add_argument("--repeat", type=int, default=cfg.repeat)
    parser.add_argument("--nf", type=int, default=cfg.nf)
    parser.add_argument("--gc", type=int, default=cfg.gc)
    parser.add_argument("--nb", type=int, default=cfg.num_rrdb_blocks)
    parser.add_argument("--sam_weight", type=float, default=cfg.sam_weight)
    parser.add_argument("--cons_weight", type=float, default=cfg.cons_weight)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default=cfg.device)
    train(parser.parse_args())