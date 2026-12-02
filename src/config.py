from dataclasses import dataclass

@dataclass
class Config:
    # Sensor & Data (Sentinel-2 L2A: 10m -> 2.5m)
    scale: int = 4
    num_channels: int = 4               # B2 (Blue), B3 (Green), B4 (Red), B8 (NIR)
    reflectance_scale: float = 10000.0  # 16-bit Sentinel-2 L2A reflectance scaling
    patch_size: int = 64                # 64x64 LR (640m) -> 256x256 HR (2.5m)
    repeat: int = 4

    # GeoAtt-RRDBNet Architecture
    nf: int = 64
    gc: int = 32
    num_rrdb_blocks: int = 12

    # Anti-Hallucination Loss Weights
    l1_weight: float = 1.0
    sam_weight: float = 0.1             # Spectral Angle Mapper (radiometric fidelity)
    cons_weight: float = 0.2            # Physical Downsampling Consistency

    # Training
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1e-4
    device: str = "cuda"