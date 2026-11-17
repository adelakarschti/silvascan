"""Compact four-level U-Net for binary forest-loss segmentation.

Input: (N, 17, H, W) normalized features; H and W must be multiples of 16.
Output: (N, 1, H, W) raw logits, not probabilities. Use sigmoid only for
soft Dice or inference, never before BCEWithLogitsLoss.
"""
import torch
from torch import nn


class DoubleConv(nn.Sequential):
    """Two padded convolutions preserve spatial resolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )


class UNet(nn.Module):
    """Four encoder/decoder levels plus a bottleneck; 16 base filters by default.

    For a 128px patch, resolutions are 128, 64, 32, 16, then 8 at the
    bottleneck. Skip connections retain local detail during reconstruction.
    No pretrained weights, augmentation, optimizer or training loop is included.
    """

    def __init__(self, in_channels=17, base_channels=16):
        super().__init__()
        if in_channels < 1 or base_channels not in (16, 32):
            raise ValueError('Use positive in_channels and 16 or 32 base channels.')
        self.in_channels = in_channels
        self.base_channels = base_channels
        widths = [base_channels * 2**i for i in range(4)]
        self.encoders = nn.ModuleList()
        previous = in_channels
        for width in widths:
            self.encoders.append(DoubleConv(previous, width))
            previous = width
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[-1], widths[-1] * 2)
        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        previous = widths[-1] * 2
        for width in reversed(widths):
            self.upsamplers.append(nn.ConvTranspose2d(previous, width, 2, stride=2))
            self.decoders.append(DoubleConv(width * 2, width))
            previous = width
        self.head = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError(f'Expected input (N, {self.in_channels}, H, W).')
        h, w = image.shape[-2:]
        if h < 16 or w < 16 or h % 16 or w % 16:
            raise ValueError('Height and width must be positive multiples of 16.')
        skips = []
        x = image
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = up(x)
            x = decoder(torch.cat((skip, x), dim=1))
        return self.head(x)
