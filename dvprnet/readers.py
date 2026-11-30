"""Semantic reader normalization and residual heads."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualChange(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        fine = self.input(x.float() / 32.0)
        coarse = F.interpolate(
            self.context(fine),
            size=fine.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.output(torch.cat((fine, coarse), 1))[:, 0]


class EvidenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv2d(8, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.out = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        f = self.fine(x.float() / 32)
        c = F.interpolate(
            self.context(f), size=f.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.out(torch.cat([f, c], dim=1))[:, 0]


def normalized(x):
    x = x.cuda(non_blocking=True).float() / 255
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


@torch.inference_mode()
def margins(readers, images):
    a, b, planes = zip(*images)
    inputs = [
        normalized(torch.from_numpy(np.stack(it).transpose(0, 3, 1, 2).copy()))
        for it in (a, b)
    ]
    result = []
    for name in ("BIT", "ChangeFormer", "ResidualChange"):
        net, t = readers[name]
        if name == "ResidualChange":
            logit = net(torch.from_numpy(np.stack(planes)).cuda())
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(*inputs)
            pred = pred[-1] if isinstance(pred, (tuple, list)) else pred
            logit = pred[:, 1].float() - pred[:, 0].float()
        result.append((logit - math.log(t / (1 - t))).clamp(-12, 12))
    return torch.stack(result, dim=1)
