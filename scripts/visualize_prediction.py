import numpy as np
import rasterio
import matplotlib.pyplot as plt

def stretch_rgb(arr):
    rgb = arr[:3].transpose(1, 2, 0).astype(np.float32) / 10000.0
    p2, p98 = np.percentile(rgb, (2, 98))
    return np.clip((rgb - p2) / (p98 - p2 + 1e-8), 0.0, 1.0)

def calc_ndvi(arr):
    r = arr[0].astype(np.float32)
    nir = arr[3].astype(np.float32)
    return (nir - r) / (nir + r + 1e-8)

with rasterio.open("spain_urban_test.tif") as s_lr, \
     rasterio.open("spain_urban_sr_2.5m.tif") as s_sr, \
     rasterio.open("spain_urban_unc.tif") as s_unc:
    lr = s_lr.read()
    sr = s_sr.read()
    unc = s_unc.read(1)

fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=300)

axes[0].imshow(stretch_rgb(lr));  axes[0].set_title("Sentinel-2 Input (10m)", fontweight="bold")
axes[1].imshow(stretch_rgb(sr));  axes[1].set_title("GeoAtt-RRDBNet (2.5m)", fontweight="bold")

im_ndvi = axes[2].imshow(calc_ndvi(sr), cmap="RdYlGn", vmin=-0.2, vmax=0.8)
axes[2].set_title("SR NDVI (B8 & B4)", fontweight="bold")

im_unc = axes[3].imshow(unc, cmap="magma")
axes[3].set_title("TTA Uncertainty (Std)", fontweight="bold")
plt.colorbar(im_unc, ax=axes[3], fraction=0.046, pad=0.04)

for ax in axes:
    ax.axis("off")

plt.suptitle("4-Band Sentinel-2 Urban Inference Proof (spain_urban)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("assets/visual_proof_spain_urban.png", bbox_inches="tight", dpi=300)
plt.show()
print("Saved: assets/visual_proof_spain_urban.png")