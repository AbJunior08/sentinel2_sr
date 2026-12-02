import os
import glob
import random
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset

def normalize_s2(img: np.ndarray, scale_factor: float = 10000.0) -> np.ndarray:
    img = img.astype(np.float32) / scale_factor
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(img, 0.0, 1.0)

class Sentinel2PairedDataset(Dataset):
    def __init__(self, lr_dir: str, hr_dir: str, scale: int = 4,
                 patch_size: int = 64, num_channels: int = 4,
                 reflectance_scale: float = 10000.0,
                 is_train: bool = True, repeat: int = 4):
        self.lr_files = sorted(glob.glob(os.path.join(lr_dir, "*.tif")))
        self.hr_files = sorted(glob.glob(os.path.join(hr_dir, "*.tif")))
        assert len(self.lr_files) == len(self.hr_files) and len(self.lr_files) > 0, \
            f"Mismatch or empty LR ({len(self.lr_files)}) / HR ({len(self.hr_files)}) directories."

        self.scale = scale
        self.patch_size = patch_size
        self.reflectance_scale = reflectance_scale
        self.is_train = is_train
        self.repeat = repeat if is_train else 1
        self.bands = list(range(1, num_channels + 1))

    def __len__(self):
        return len(self.lr_files) * self.repeat

    def __getitem__(self, idx):
        if idx >= len(self) or idx < 0:
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self)}")

        file_idx = idx % len(self.lr_files)
        with rasterio.open(self.lr_files[file_idx]) as src_lr, rasterio.open(self.hr_files[file_idx]) as src_hr:
            h_lr, w_lr = src_lr.height, src_lr.width

            if self.is_train:
                ps = min(self.patch_size, h_lr, w_lr)
                top = random.randint(0, h_lr - ps)
                left = random.randint(0, w_lr - ps)
            else:
                ps = min(128, h_lr, w_lr)
                top = (h_lr - ps) // 2
                left = (w_lr - ps) // 2

            lr_win = Window(left, top, ps, ps)
            hr_win = Window(left * self.scale, top * self.scale, ps * self.scale, ps * self.scale)

            lr = src_lr.read(self.bands, window=lr_win)
            hr = src_hr.read(self.bands, window=hr_win)

        lr = normalize_s2(lr, self.reflectance_scale)
        hr = normalize_s2(hr, self.reflectance_scale)

        if self.is_train:
            if random.random() < 0.5:
                lr, hr = np.flip(lr, axis=2).copy(), np.flip(hr, axis=2).copy()
            if random.random() < 0.5:
                lr, hr = np.flip(lr, axis=1).copy(), np.flip(hr, axis=1).copy()
            k = random.randint(0, 3)
            if k > 0:
                lr, hr = np.rot90(lr, k, axes=(1, 2)).copy(), np.rot90(hr, k, axes=(1, 2)).copy()

        return torch.from_numpy(lr), torch.from_numpy(hr)