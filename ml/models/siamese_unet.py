"""Siamese U-Net change-detection architecture with shared ResNet34 encoder."""

from __future__ import annotations

from dataclasses import dataclass

import segmentation_models_pytorch as smp
import torch
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from torch import Tensor, nn


@dataclass(frozen=True)
class SiameseUNetConfig:
    """Architecture configuration for SiameseUNet."""

    encoder_name: str = "resnet34"
    in_channels: int = 3
    pretrained: bool = True
    freeze_encoder_stages: int = 0
    decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16)


def adapt_conv1_layer(conv1: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Adapt an RGB 3-channel stem Conv2d to arbitrary band counts via replication and rescaling."""
    if in_channels <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}.")
    if conv1.in_channels == in_channels:
        return conv1

    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv1.out_channels,
        kernel_size=conv1.kernel_size,
        stride=conv1.stride,
        padding=conv1.padding,
        dilation=conv1.dilation,
        groups=conv1.groups,
        bias=conv1.bias is not None,
        padding_mode=conv1.padding_mode,
    )

    with torch.no_grad():
        src_weight = conv1.weight  # (out_c, 3, kH, kW)
        src_c = src_weight.shape[1]
        scale = float(src_c) / float(in_channels)
        if in_channels >= src_c:
            indices = [idx % src_c for idx in range(in_channels)]
            adapted = src_weight[:, indices, :, :] * scale
        else:
            adapted = src_weight[:, :in_channels, :, :] * scale
        new_conv.weight.copy_(adapted)
        if conv1.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv1.bias)

    return new_conv


class ScaleFusionBlock(nn.Module):
    """Fuse Date A, Date B, and |A - B| feature maps at a single encoder scale."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat_a: Tensor, feat_b: Tensor) -> Tensor:
        diff = torch.abs(feat_a - feat_b)
        fused = torch.cat((feat_a, feat_b, diff), dim=1)
        return self.proj(fused)


class SiameseUNet(nn.Module):
    """Shared-encoder Siamese U-Net with multi-scale abs-diff + concatenation fusion."""

    def __init__(self, config: SiameseUNetConfig) -> None:
        super().__init__()
        self.config = config
        weights = "imagenet" if config.pretrained else None

        if config.pretrained and config.in_channels != 3:
            self.encoder = smp.encoders.get_encoder(
                config.encoder_name,
                in_channels=3,
                depth=5,
                weights="imagenet",
            )
            if not hasattr(self.encoder, "conv1") or not isinstance(self.encoder.conv1, nn.Conv2d):
                raise ValueError(
                    f"Encoder '{config.encoder_name}' does not expose a Conv2d conv1 stem."
                )
            self.encoder.conv1 = adapt_conv1_layer(self.encoder.conv1, config.in_channels)
            encoder_channels = [config.in_channels, *self.encoder.out_channels[1:]]
        else:
            self.encoder = smp.encoders.get_encoder(
                config.encoder_name,
                in_channels=config.in_channels,
                depth=5,
                weights=weights,
            )
            encoder_channels = list(self.encoder.out_channels)

        self._apply_encoder_freeze(config.freeze_encoder_stages)

        self.fusion_blocks = nn.ModuleList(ScaleFusionBlock(ch) for ch in encoder_channels[1:])
        self.decoder = UnetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=config.decoder_channels,
            n_blocks=5,
        )
        self.segmentation_head = SegmentationHead(
            in_channels=config.decoder_channels[-1],
            out_channels=1,
            kernel_size=3,
            activation=None,
        )

    def _apply_encoder_freeze(self, freeze_stages: int) -> None:
        """Optionally freeze early encoder layers to limit overfitting on small datasets."""
        if freeze_stages <= 0:
            return
        stage_groups = [
            ("conv1", "bn1"),
            ("layer1",),
            ("layer2",),
            ("layer3",),
            ("layer4",),
        ]
        for group in stage_groups[:freeze_stages]:
            for attr in group:
                module = getattr(self.encoder, attr, None)
                if isinstance(module, nn.Module):
                    for param in module.parameters():
                        param.requires_grad = False

    def forward(self, image_a: Tensor, image_b: Tensor) -> Tensor:
        """Compute change-detection logits (B, 1, H, W) from aligned (B, C, H, W) pairs."""
        if image_a.shape != image_b.shape:
            raise ValueError(
                f"Input pair shapes must match, got {image_a.shape} vs {image_b.shape}."
            )

        feats_a = self.encoder(image_a)
        feats_b = self.encoder(image_b)

        fused_features: list[Tensor] = [torch.abs(image_a - image_b)]
        for block, feat_a, feat_b in zip(self.fusion_blocks, feats_a[1:], feats_b[1:], strict=True):
            fused_features.append(block(feat_a, feat_b))

        decoder_out = self.decoder(fused_features)
        return self.segmentation_head(decoder_out)
