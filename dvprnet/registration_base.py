"""Dense correspondence extraction and verification of the two initial estimates."""

import cv2
import numpy as np
import torch

from .geometry import (
    CORNERS,
    OFFSETS,
    estimate,
    fit,
    guarded_blend,
    local_correlations,
    ncc_refine,
    project,
    shape_guard,
    weighted_homography,
)
from .weighting import HELD, POINTS, guarded, pad, solve, spread, visual_selection


@torch.inference_mode()
def dense_matches(model, images):
    x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
    warp, confidence = model.match(x, x.flip(0))
    qn = warp[0, 4::8, 4::8, 2:]
    back = torch.nn.functional.grid_sample(
        warp[1:2, :, :, 2:].permute(0, 3, 1, 2), qn[None], align_corners=False
    )[0].permute(1, 2, 0)
    xy = warp[0, 4::8, 4::8, :2]
    round_trip = ((back - xy).norm(dim=-1) * 256).cpu().numpy()
    confidence = confidence[0, 4::8, 4::8].cpu().numpy()
    pts = ((torch.cat([xy, qn], -1) + 1) * 256 - 0.5).cpu().numpy()
    # Four points per 32 px cell, selected by the original dense confidence.
    cell = np.arange(4096).reshape(16, 4, 16, 4).transpose(0, 2, 1, 3).reshape(256, 16)
    ids = cell[
        np.arange(256)[:, None],
        np.argsort(-confidence.ravel()[cell], axis=1, kind="stable")[:, :4],
    ].ravel()
    p, q = pts.reshape(-1, 4)[ids, :2], pts.reshape(-1, 4)[ids, 2:]
    valid = np.isfinite(q).all(1) & (q.min(1) >= 2) & (q.max(1) <= 509)
    ids, p, q = ids[valid], p[valid].copy(), q[valid].copy()
    c, cycle = confidence.ravel()[ids], round_trip.ravel()[ids]
    cv2.setRNGSeed(2026)
    H, inliers = estimate(p, q)
    return dict(
        p=p,
        q=q,
        confidence=c,
        cycle=cycle,
        inliers=inliers,
        H=H if H is not None else np.full((3, 3), np.nan),
    )


def spatial_area(points):
    return (
        cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / 512**2
        if len(points) >= 3
        else 0.0
    )


def photo_score(images, H):
    if not shape_guard(H):
        return -1.0
    ga, gb = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in images)
    a = cv2.warpPerspective(ga, H, (512, 512))
    mask = (
        cv2.warpPerspective(np.ones_like(ga), H, (512, 512), flags=cv2.INTER_NEAREST)
        > 0
    )

    def tiles(x):
        return x.reshape(16, 32, 16, 32).transpose(0, 2, 1, 3).reshape(256, 1024)

    x, y, valid = tiles(a), tiles(gb), tiles(mask)
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    sd_x, sd_y = x.std(1), y.std(1)
    use = (valid.mean(1) >= 0.99) & (sd_x >= 3) & (sd_y >= 3)
    if use.sum() < 32:
        return -1.0
    return float(np.median((x[use] * y[use]).mean(1) / (sd_x[use] * sd_y[use])))


def refine_dense(images, dense, base, radius=2):
    if not shape_guard(base) or len(dense["p"]) < 32:
        return base, False
    p = dense["p"]
    predicted = project(p, base)
    delta = np.linalg.norm(predicted - dense["q"], axis=1)
    ids = np.flatnonzero(
        (dense["cycle"] <= 4)
        & (delta <= 4)
        & (p.min(1) >= 8)
        & (p.max(1) <= 503)
        & (predicted.min(1) >= 8)
        & (predicted.max(1) <= 503)
    )
    ids = spread(p, ids, 512)
    if len(ids) < 32:
        return base, False
    p, q0 = p[ids], predicted[ids].astype(np.float32)
    q, peak, margin = ncc_refine(*images, p, q0, base, radius)
    good = (peak >= 0.65) & (margin >= 0.002) & (abs(q - q0).max(1) <= radius + 0.25)
    p, q, peak, margin = p[good], q[good], peak[good], margin[good]
    if len(p) < 32 or spatial_area(p) < 0.10:
        return base, False
    held = np.arange(len(p)) % 5 == 0
    w = peak * np.minimum(1, margin / 0.05)
    w = w[~held]
    H = fit(p[~held], q[~held], w / w.sum().clip(1e-9), base)
    if (
        not shape_guard(H)
        or np.linalg.norm(project(CORNERS, H) - project(CORNERS, base), axis=1).max()
        > 3
    ):
        return base, False
    before = np.linalg.norm(project(p[held], base) - q[held], axis=1)
    after = np.linalg.norm(project(p[held], H) - q[held], axis=1)
    m0, m1 = np.median(before), np.median(after)
    p0, p1 = np.quantile(before, 0.9), np.quantile(after, 0.9)
    accept = (
        m1 <= m0 + 0.01 and p1 <= p0 + 0.05 and (m1 + 0.002 < m0 or p1 + 0.005 < p0)
    )
    return (H, True) if accept else (base, False)


def select_branch(images, H, active, efficient, count, cover):
    if not shape_guard(H):
        return efficient, "efficient_fallback"
    if shape_guard(efficient) and count >= 40 and cover >= 0.05:
        distance = np.linalg.norm(
            project(CORNERS, H) - project(CORNERS, efficient), axis=1
        ).max()
        if (
            distance <= 0.45
            or photo_score(images, efficient) > photo_score(images, H) + 0.05
        ):
            return efficient, "efficient_consensus"
    return H, "dense_refined" if active else "dense_adapter"


def adapter_fit(images, dense, adapter):
    chosen, held = visual_selection(dense)
    p, q = dense["p"][chosen], dense["q"][chosen]
    raw = dense["H"]
    usable = shape_guard(raw)
    seed = raw if usable else np.eye(3)
    corr = local_correlations(*images, p, q, seed).reshape(len(p), 3, 25)
    delta = (project(p, seed) - q) / 3 if len(p) else p
    visual = np.column_stack(
        [
            p / 256 - 1,
            q / 256 - 1,
            delta.clip(-8, 8),
            np.linalg.norm(delta, axis=1).clip(0, 8),
            dense["confidence"][chosen],
            np.minimum(dense["cycle"][chosen] / 4, 8),
            dense["inliers"][chosen],
            corr[:, :, 12],
            corr.max(-1),
        ]
    )
    cells = np.clip(p // 128, 0, 3).astype(int)
    bins = np.eye(16, dtype=np.float32)[cells[:, 0] + 4 * cells[:, 1]]
    inputs = {
        "raw": raw.astype(np.float64),
        "H0": seed.astype(np.float64),
        "usable": np.bool_(usable),
        "held": np.arange(HELD) < len(held),
        "hp": pad(dense["p"][held], HELD),
        "hq": pad(dense["q"][held], HELD),
    }
    for name, value in {
        "p": p,
        "q": q,
        "visual": visual,
        "structure": np.zeros((len(p), 23), np.float32),
        "bins": bins,
        "base": np.full(len(p), 1 / max(1, len(p))),
        "is_curve": np.zeros(len(p), dtype=bool),
    }.items():
        inputs[name] = pad(value, POINTS)
    tensors = {
        name: torch.as_tensor(np.stack([value]), device="cuda")
        for name, value in inputs.items()
    }
    homography, eligible = solve(tensors, adapter(tensors))
    selected, _ = guarded(tensors, homography, eligible)
    return selected[0].cpu().numpy()


def efficient_ncc(images, backbones):
    points, targets = backbones.efficient_matches(*images)
    cv2.setRNGSeed(2026)
    h, inside = estimate(points, targets)
    if h is None:
        return np.full((3, 3), np.nan), 0, 0.0
    if len(points) > 512:
        available, other = np.flatnonzero(inside), np.flatnonzero(~inside)
        in_count = min(len(available), 448 if len(other) >= 64 else 512 - len(other))
        out_count = min(len(other), 512 - in_count)
        ids = np.r_[
            available[np.linspace(0, len(available) - 1, in_count, dtype=int)],
            other[np.linspace(0, len(other) - 1, out_count, dtype=int)],
        ]
    else:
        ids = np.arange(len(points))
    p = points[ids].astype(np.float32)
    q = targets[ids].astype(np.float32)
    correlations = local_correlations(*images, p, q, h)
    heat = correlations[:, 25:50] * 8
    heat = np.exp(heat - heat.max(1, keepdims=True))
    heat /= np.maximum(1e-8, heat.sum(1, keepdims=True))
    correction = heat @ OFFSETS
    mask = (
        inside[ids]
        & (p.min(1) >= 8)
        & (p.max(1) <= 503)
        & (q.min(1) >= 8)
        & (q.max(1) <= 503)
    )
    data = {
        "p": p,
        "q": q,
        "H0": h,
        "mask": mask.astype(np.float32),
        "usable": np.array(True),
    }
    tensors = {
        name: torch.as_tensor(np.stack([value]), device="cuda")
        for name, value in data.items()
    }
    shifts = torch.as_tensor(correction[None], device="cuda")
    refined = weighted_homography(
        tensors, shifts, torch.zeros_like(tensors["mask"]), power=0.0
    )
    selected, _ = guarded_blend(refined[0].cpu().numpy(), h, 1.0)
    return selected, int(inside.sum()), spatial_area(points[inside])


@torch.inference_mode()
def register(images, backbones, adapter):
    dense = dense_matches(backbones.roma, images)
    initial = adapter_fit(images, dense, adapter)
    h, active = refine_dense(images, dense, initial)
    efficient, count, coverage = efficient_ncc(images, backbones)
    selected, _ = select_branch(images, h, active, efficient, count, coverage)
    return selected
