import torch
import torch.nn as nn
import torch.nn.functional as F

class PhysicalSpectralSpatialLoss(nn.Module):
    def __init__(self, scale: int = 4, l1_weight: float = 1.0,
                 sam_weight: float = 0.1, cons_weight: float = 0.2):
        super().__init__()
        self.scale = scale
        self.l1_weight = l1_weight
        self.sam_weight = sam_weight
        self.cons_weight = cons_weight
        self.l1 = nn.L1Loss()

    def sam_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dot = torch.sum(pred * target, dim=1)
        norm_p = torch.norm(pred, dim=1)
        norm_t = torch.norm(target, dim=1)
        cos_sim = torch.clamp(dot / (norm_p * norm_t + 1e-8), -1.0 + 1e-6, 1.0 - 1e-6)
        return torch.mean(torch.acos(cos_sim))

    def downsampling_consistency_loss(self, pred: torch.Tensor, lr_input: torch.Tensor) -> torch.Tensor:
        # Area-averaging simulates physical sensor integration back to 10m
        pred_down = F.interpolate(pred, size=lr_input.shape[-2:], mode="area")
        return self.l1(pred_down, lr_input)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, lr_input: torch.Tensor):
        l_l1 = self.l1(pred, target)
        l_sam = self.sam_loss(pred, target) if self.sam_weight > 0 else torch.tensor(0.0, device=pred.device)
        l_cons = self.downsampling_consistency_loss(pred, lr_input) if self.cons_weight > 0 else torch.tensor(0.0, device=pred.device)
        total = self.l1_weight * l_l1 + self.sam_weight * l_sam + self.cons_weight * l_cons
        return total, {"l1": l_l1.item(), "sam": l_sam.item(), "cons": l_cons.item()}