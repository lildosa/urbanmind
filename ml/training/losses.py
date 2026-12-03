"""BCEWithLogits + soft Dice loss supporting valid pixel masks."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy (with logits) and soft Dice loss."""

    def __init__(
        self,
        *,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float = 1.0,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.pos_weight_value = pos_weight
        self.smooth = smooth
        self.register_buffer("pos_weight_tensor", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute masked BCE + Dice loss for (B, 1, H, W) logits and targets."""
        if logits.shape != targets.shape:
            raise ValueError(f"Shape mismatch: logits {logits.shape} vs targets {targets.shape}.")

        targets_f = targets.float()
        bce_raw = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets_f,
            pos_weight=self.pos_weight_tensor.to(device=logits.device, dtype=logits.dtype),
            reduction="none",
        )

        probs = torch.sigmoid(logits)
        if valid_mask is not None:
            mask_f = valid_mask.float()
            if mask_f.ndim == 3:
                mask_f = mask_f.unsqueeze(1)
            denom = mask_f.sum().clamp_min(1.0)
            bce_loss = (bce_raw * mask_f).sum() / denom
            probs_masked = probs * mask_f
            targets_masked = targets_f * mask_f
        else:
            bce_loss = bce_raw.mean()
            probs_masked = probs
            targets_masked = targets_f

        intersection = (probs_masked * targets_masked).sum(dim=(1, 2, 3))
        union = probs_masked.sum(dim=(1, 2, 3)) + targets_masked.sum(dim=(1, 2, 3))
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = (1.0 - dice_score).mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
