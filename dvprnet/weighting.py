"""Dense correspondence weights and robust homography fitting."""

import numpy as np
import torch
from torch import nn

from .geometry import local_correlations, project as project_points, shape_guard

VISUAL = 320
HELD = 64
POINTS = 384


class CorrespondenceWeights(nn.Module):
    def __init__(self, use_structure):
        super().__init__()
        self.use_structure = use_structure
        self.encode = nn.Sequential(
            nn.Linear(39, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 48), nn.GELU()
        )
        self.score = nn.Sequential(nn.Linear(144, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def logits(self, inputs):
        structure = inputs["structure"]
        if not self.use_structure:
            structure = torch.zeros_like(structure)
        tokens = self.encode(torch.cat([inputs["visual"], structure], dim=-1))
        valid = (inputs["base"] > 0).unsqueeze(-1)
        bins = inputs["bins"] * valid
        cells = bins.transpose(1, 2)
        local = bins @ ((cells @ tokens) / cells.sum(-1, keepdim=True).clamp_min(1))
        global_mean = (tokens * valid).sum(1, keepdim=True) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        context = torch.cat([tokens, local, global_mean.expand_as(tokens)], dim=-1)
        return self.score(context).squeeze(-1)

    @staticmethod
    def multiplier(logits):
        return (1.6 * logits.tanh()).exp()

    def forward(self, inputs):
        return self.multiplier(self.logits(inputs))


def project(points, homography):
    points = points.to(homography.dtype)
    warped = torch.cat(
        [points, torch.ones_like(points[..., :1])], dim=-1
    ) @ homography.transpose(-1, -2)
    denominator = warped[..., 2:]
    safe = torch.where(
        denominator < 0, -denominator.abs().clamp_min(1e-6), denominator.clamp_min(1e-6)
    )
    return warped[..., :2] / safe


def normal_weights(inputs, multiplier, visual_only):
    weight = inputs["base"].double() * multiplier
    curve = inputs["is_curve"].bool()
    visual_weight = weight.masked_fill(curve, 0)
    if visual_only:
        return visual_weight / visual_weight.sum(1, keepdim=True).clamp_min(1e-9)
    curve_weight = weight.masked_fill(~curve, 0)
    scale = (
        0.2
        * visual_weight.sum(1, keepdim=True)
        / curve_weight.sum(1, keepdim=True).clamp_min(1e-9)
    ).clamp_max(1)
    weight = visual_weight + scale * curve_weight
    return weight / weight.sum(1, keepdim=True).clamp_min(1e-9)


def solve(inputs, multiplier=1.0, visual_only=False):
    p, q = inputs["p"].double() / 256 - 1, inputs["q"].double() / 256 - 1
    source = inputs["H0"].double()
    S = p.new_tensor([[1 / 256, 0, -1], [0, 1 / 256, -1], [0, 0, 1]])
    Si = p.new_tensor([[256, 0, 256], [0, 256, 256], [0, 0, 1]])
    initial = S @ source @ Si
    initial = initial / initial[:, 2:3, 2:3]
    prior = initial.flatten(1)[:, :8]
    x, y = p.unbind(-1)
    u, v = q.unbind(-1)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    A = torch.stack(
        [
            torch.stack([x, y, one, zero, zero, zero, -u * x, -u * y], dim=-1),
            torch.stack([zero, zero, zero, x, y, one, -v * x, -v * y], dim=-1),
        ],
        dim=2,
    ).flatten(1, 2)
    target = q.flatten(1)
    base = normal_weights(inputs, multiplier, visual_only)
    H = initial
    identity = torch.eye(8, dtype=p.dtype, device=p.device) * 1e-4
    for _ in range(3):
        error_sq = (project(p, H) - q).square().sum(-1) * 256**2
        weight = base / (1 + error_sq / 4)
        w = weight.repeat_interleave(2, dim=1)
        normal = A.transpose(1, 2) @ (A * w[..., None]) + identity
        rhs = (A.transpose(1, 2) @ (target * w)[..., None]).squeeze(-1) + 1e-4 * prior
        theta = torch.linalg.solve_ex(normal, rhs).result
        H = torch.cat([theta, torch.ones_like(theta[:, :1])], dim=1).reshape(-1, 3, 3)
    effective_count = weight.sum(1).square() / weight.square().sum(1).clamp_min(1e-12)
    normalized = weight / weight.sum(1, keepdim=True).clamp_min(1e-12)
    centered = p - (p * normalized[..., None]).sum(1, keepdim=True)
    cov = centered.transpose(1, 2) @ (centered * normalized[..., None])
    min_variance = (
        cov[:, 0, 0]
        + cov[:, 1, 1]
        - ((cov[:, 0, 0] - cov[:, 1, 1]).square() + 4 * cov[:, 0, 1].square())
        .clamp_min(1e-14)
        .sqrt()
    ) / 2
    eligible = (
        inputs["usable"].bool() & (effective_count >= 8) & (min_variance >= 0.005)
    )
    H = Si @ H @ S
    safe_scale = torch.where(H[:, 2:3, 2:3].abs() > 1e-8, H[:, 2:3, 2:3], 1.0)
    return H / safe_scale, eligible


def guarded(inputs, homography, eligible):
    corners = homography.new_tensor([[0, 0], [511, 0], [511, 511], [0, 511]])
    p = project(corners.expand(len(homography), -1, -1), homography)
    p0 = project(corners.expand(len(homography), -1, -1), inputs["H0"])
    update = (p - p0).norm(dim=-1).amax(dim=1)
    e0 = (project(inputs["hp"], inputs["H0"]) - inputs["hq"]).norm(dim=-1)
    e1 = (project(inputs["hp"], homography) - inputs["hq"]).norm(dim=-1)
    held = inputs["held"].bool()
    count = held.sum(1)
    ids = torch.stack(
        [(count - 1).clamp_min(0) // 2, (0.9 * (count - 1).clamp_min(0)).long()], dim=1
    )
    quantile0 = e0.masked_fill(~held, torch.inf).sort(dim=1).values.gather(1, ids)
    quantile1 = e1.masked_fill(~held, torch.inf).sort(dim=1).values.gather(1, ids)
    pass_hold = ((quantile1 <= quantile0 + p.new_tensor([0.05, 0.2])).all(1)) | (
        count < 4
    )
    safe = eligible & homography.isfinite().all((1, 2)) & (update <= 8) & pass_hold
    return torch.where(safe[:, None, None], homography, inputs["raw"]), safe


def spread(p, ids, limit):
    """Take spatial rounds, keeping the original quality order inside each cell."""
    if len(ids) <= limit:
        return ids
    xy = np.clip(p[ids] // 64, 0, 7).astype(int)
    cell = xy[:, 0] + xy[:, 1] * 8
    buckets = [ids[cell == i] for i in range(64)]
    selected = [
        b[k] for k in range(max(map(len, buckets))) for b in buckets if len(b) > k
    ]
    return np.asarray(selected[:limit])


def visual_selection(z):
    p, q = z["p"], z["q"]
    valid = np.isfinite(p).all(1) & np.isfinite(q).all(1)
    inside = np.flatnonzero(valid & z["inliers"].astype(bool))
    outside = np.flatnonzero(valid & ~z["inliers"].astype(bool))
    if len(inside) >= 20:
        hold = spread(p, inside[::5], HELD)
        inside = np.setdiff1d(inside, hold, assume_unique=True)
    else:
        hold = inside[:0]
    outer_count = min(len(outside), max(64, VISUAL - len(inside)))
    select = np.r_[
        spread(p, inside, VISUAL - outer_count), spread(p, outside, outer_count)
    ]
    return select, hold


def pad(values, count):
    return np.pad(
        np.asarray(values, np.float32),
        [(0, count - len(values))] + [(0, 0)] * (values.ndim - 1),
    )
