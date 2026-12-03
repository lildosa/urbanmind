"""Unit tests for Siamese U-Net shapes, stem adaptation, freezing, and BCE+Dice loss."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig, adapt_conv1_layer
from ml.training.losses import BCEDiceLoss


@pytest.mark.parametrize("in_channels", [3, 4, 6])
def test_siamese_unet_output_shape(in_channels: int) -> None:
    model = SiameseUNet(
        SiameseUNetConfig(
            encoder_name="resnet34",
            in_channels=in_channels,
            pretrained=False,
        )
    )
    model.eval()
    img_a = torch.randn(2, in_channels, 256, 256)
    img_b = torch.randn(2, in_channels, 256, 256)

    with torch.no_grad():
        logits = model(img_a, img_b)

    assert logits.shape == (2, 1, 256, 256)
    assert torch.isfinite(logits).all()


def test_siamese_unet_rejects_mismatched_input_shapes() -> None:
    model = SiameseUNet(SiameseUNetConfig(in_channels=3, pretrained=False))
    with pytest.raises(ValueError, match="must match"):
        model(torch.randn(1, 3, 256, 256), torch.randn(1, 3, 128, 128))


def test_adapt_conv1_layer_replicates_and_rescales_weights() -> None:
    conv3 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        conv3.weight[:, 0] = 1.0
        conv3.weight[:, 1] = 2.0
        conv3.weight[:, 2] = 3.0

    conv6 = adapt_conv1_layer(conv3, in_channels=6)
    assert conv6.in_channels == 6
    assert conv6.out_channels == 64
    assert torch.allclose(conv6.weight[:, 0], torch.full_like(conv6.weight[:, 0], 0.5))
    assert torch.allclose(conv6.weight[:, 3], torch.full_like(conv6.weight[:, 3], 0.5))
    assert torch.allclose(conv6.weight[:, 2], torch.full_like(conv6.weight[:, 2], 1.5))
    # Sum across channels is preserved (1+2+3 == 0.5+1+1.5+0.5+1+1.5)
    assert torch.allclose(conv6.weight.sum(dim=1), conv3.weight.sum(dim=1))


def test_freeze_encoder_stages_locks_stem_and_layer1_only() -> None:
    model = SiameseUNet(
        SiameseUNetConfig(
            in_channels=4,
            pretrained=False,
            freeze_encoder_stages=2,
        )
    )
    assert all(not p.requires_grad for p in model.encoder.conv1.parameters())
    assert all(not p.requires_grad for p in model.encoder.bn1.parameters())
    assert all(not p.requires_grad for p in model.encoder.layer1.parameters())
    assert all(p.requires_grad for p in model.encoder.layer2.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())


def test_bce_dice_loss_backward_and_masking() -> None:
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=2.0)
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    targets = torch.randint(0, 2, (2, 1, 32, 32)).float()
    valid_mask = torch.ones((2, 32, 32), dtype=torch.bool)
    valid_mask[:, :8, :8] = False

    loss = criterion(logits, targets, valid_mask=valid_mask)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
