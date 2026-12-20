"""U-Net++ (nested skip pathways) with a pluggable encoder.

Two encoder options, matching the deck's experiments:
    encoder="resnet34"  ImageNet-pretrained ResNet-34 (Exp 2 champion signal)
    encoder="scratch"   small from-scratch encoder (baseline comparisons)

Decoder layout (levels i = 0 shallow .. 4 deep, j = nested depth):
    X[i][0] = encoder feature at level i
    X[i][j] = ConvBlock( concat[ upsample(X[i+1][j-1]), X[i][0..j-1] ] )
    output  = X[0][4] -> 1x1 conv to num_classes

Input must be divisible by 32 (256x256 tiles satisfy this); arbitrary-size
images are handled tile-by-tile in src/inference.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.models.checkpointing import checkpoint_context


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SafeBatchNorm2d(nn.BatchNorm2d):
    def forward(self, x):
        if self.training and x.numel() // x.shape[1] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False,
                                self.momentum, self.eps)
        return super().forward(x)


class ScratchEncoder(nn.Module):
    """5-level encoder mirroring ResNet feature sizes at /2../32 (smaller)."""

    def __init__(self, in_channels: int = 3,
                 channels: list[int] | None = None):
        super().__init__()
        self.channels = channels or [32, 64, 128, 256, 512]
        self.stem = ConvBlock(in_channels, self.channels[0])
        self.blocks = nn.ModuleList(
            [ConvBlock(self.channels[i], self.channels[i + 1])
             for i in range(len(self.channels) - 1)])
        self.pool = nn.MaxPool2d(2)

    def forward(self, x) -> list[torch.Tensor]:
        # stem output is /1; each level pools first, so strides are
        # /2, /4, /8, /16, /32 - matching the ResNet-34 encoder.
        features = []
        current = self.pool(self.stem(x))        # level 0: /2
        features.append(current)
        for block in self.blocks:                # levels 1..4
            current = block(self.pool(current))
            features.append(current)
        return features


class ResNet34Encoder(nn.Module):
    """ImageNet ResNet-34 truncated to its 5 feature levels.

    channels: [64, 64, 128, 256, 512] at strides [/2, /4, /8, /16, /32].
    """

    def __init__(self, weights: str | None = "imagenet"):
        super().__init__()
        from torchvision.models import resnet34
        from torchvision.models import ResNet34_Weights

        w = None
        if weights == "imagenet":
            w = ResNet34_Weights.IMAGENET1K_V1
        backbone = resnet34(weights=w)
        self.channels = [64, 64, 128, 256, 512]
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x) -> list[torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        f0 = x                                   # /2, 64ch
        f1 = self.layer1(self.maxpool(f0))       # /4, 64ch
        f2 = self.layer2(f1)                     # /8, 128ch
        f3 = self.layer3(f2)                     # /16, 256ch
        f4 = self.layer4(f3)                     # /32, 512ch
        return [f0, f1, f2, f3, f4]


class ASPPBottleneck(nn.Module):
    """Multi-scale context at the bottleneck (single-factor Exp-2 variant).

    Parallel dilated convolutions (rates 1/2/3 - the /32 bottleneck of a
    256px tile is only 8x8, so larger rates add nothing) plus a global-pool
    branch, fused back to the original channel count. Steel defects vary
    hugely in size (hairline scratches vs broad scale patches), so explicit
    multi-scale context at the bottleneck can help; enable with
    ``use_aspp=True`` and A/B it against the champion on validation only.
    """

    def __init__(self, in_ch: int, branch_ch: int | None = None):
        super().__init__()
        branch_ch = branch_ch or max(in_ch // 2, 32)
        branches = [nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True))]
        for dilation in (2, 3):
            branches.append(nn.Sequential(
                nn.Conv2d(in_ch, branch_ch, 3, padding=dilation,
                          dilation=dilation, bias=False),
                nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True)))
        self.branches = nn.ModuleList(branches)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_conv = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            SafeBatchNorm2d(branch_ch), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * 4, in_ch, 1, bias=False),
            nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        global_feat = F.interpolate(
            self.global_conv(self.global_pool(x)), size=x.shape[-2:],
            mode="bilinear", align_corners=False)
        feats = [branch(x) for branch in self.branches] + [global_feat]
        return self.fuse(torch.cat(feats, dim=1))


class UNetPP(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 5,
                 encoder: str = "resnet34",
                 encoder_weights: str | None = "imagenet",
                 deep_supervision: bool = False,
                 use_aspp: bool = False,
                 gradient_checkpointing: bool = False):
        super().__init__()
        self.encoder_name = encoder
        self.deep_supervision = deep_supervision
        self.gradient_checkpointing = gradient_checkpointing
        if encoder == "resnet34":
            self.encoder = ResNet34Encoder(weights=encoder_weights)
        elif encoder == "scratch":
            self.encoder = ScratchEncoder(in_channels=in_channels)
        else:
            raise ValueError(f"Unknown encoder '{encoder}'. Use 'resnet34' or 'scratch'.")
        self.encoder_channels: list[int] = self.encoder.channels
        self.use_aspp = use_aspp
        self.aspp = (ASPPBottleneck(self.encoder_channels[-1])
                     if use_aspp else None)

        nodes = {}
        for i in range(4):                       # levels 0..3 have nested nodes
            for j in range(1, 5 - i):
                in_ch = self.encoder_channels[i + 1] + j * self.encoder_channels[i]
                nodes[f"X{i}_{j}"] = ConvBlock(in_ch, self.encoder_channels[i])
        self.nodes = nn.ModuleDict(nodes)
        self.final_conv = nn.Conv2d(self.encoder_channels[0], num_classes, 1)
        if deep_supervision:
            self.aux_convs = nn.ModuleList(
                [nn.Conv2d(self.encoder_channels[0], num_classes, 1) for _ in range(3)])

    def forward(self, x):
        feats = self.encoder(x)  # list of 5, shallow -> deep
        if self.aspp is not None:
            feats[-1] = self.aspp(feats[-1])
        grid = [[None] * 5 for _ in range(5)]
        for i in range(5):
            grid[i][0] = feats[i]
        for j in range(1, 5):
            for i in range(0, 5 - j):
                up = F.interpolate(grid[i + 1][j - 1], size=grid[i][0].shape[-2:],
                                   mode="bilinear", align_corners=False)
                concat = torch.cat([up] + [grid[i][k] for k in range(j)], dim=1)
                node = self.nodes[f"X{i}_{j}"]
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    grid[i][j] = checkpoint(
                        node, concat, use_reentrant=False,
                        context_fn=lambda: checkpoint_context(node))
                else:
                    grid[i][j] = node(concat)
        out = self.final_conv(grid[0][4])
        # Level-0 features are at /2 resolution (stem conv / first pool), so
        # logits are upsampled back to the input size before returning.
        target_size = x.shape[-2:]
        if out.shape[-2:] != target_size:
            out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        if self.deep_supervision:
            aux = [grid[0][1], grid[0][2], grid[0][3]]
            aux_outs = []
            for conv, a in zip(self.aux_convs, aux):
                aux_logits = conv(a)
                if aux_logits.shape[-2:] != target_size:
                    aux_logits = F.interpolate(aux_logits, size=target_size,
                                               mode="bilinear", align_corners=False)
                aux_outs.append(aux_logits)
            return out, aux_outs
        return out
