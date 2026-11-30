"""Projective geometry and local normalized cross-correlation."""

import cv2
import numpy as np
import torch

CORNERS = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
OFFSETS = np.float32([(x, y) for y in range(-2, 3) for x in range(-2, 3)])


def project(xy, H):
    if not len(xy):
        return xy.copy()
    return cv2.perspectiveTransform(
        np.float64(xy).reshape(-1, 1, 2), np.float64(H)
    ).reshape(-1, 2)


def shape_guard(H):
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-8:
        return False
    corners = project(CORNERS, H)
    return bool(
        np.isfinite(corners).all()
        and cv2.contourArea(corners.astype(np.float32)) > 512 * 512 * 0.25
        and cv2.contourArea(corners.astype(np.float32)) < 512 * 512 * 4
    )


def ncc_refine(a, b, p, q, H, radius):
    if not len(p):
        return q, np.zeros(0), np.zeros(0)
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    hp = project(p, H)
    den = p[:, 0] * H[2, 0] + p[:, 1] * H[2, 1] + H[2, 2]
    jac = np.stack(
        [
            (H[0, 0] - hp[:, 0] * H[2, 0]) / den,
            (H[0, 1] - hp[:, 0] * H[2, 1]) / den,
            (H[1, 0] - hp[:, 1] * H[2, 0]) / den,
            (H[1, 1] - hp[:, 1] * H[2, 1]) / den,
        ],
        1,
    ).reshape(-1, 2, 2)
    bad = ~np.isfinite(jac).all((1, 2)) | (np.abs(np.linalg.det(jac)) < 0.05)
    jac[bad] = np.eye(2)
    inverse = np.clip(np.linalg.inv(jac), -3, 3)
    offset = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), -1).reshape(
        -1, 2
    )
    xy = p[:, None] + np.einsum("nij,kj->nki", inverse, offset)
    size = 9 + radius * 2
    yy, xx = np.meshgrid(
        np.arange(-4 - radius, 5 + radius),
        np.arange(-4 - radius, 5 + radius),
        indexing="ij",
    )
    target = cv2.remap(
        gb,
        (q[:, 0, None, None] + xx).reshape(-1, size).astype(np.float32),
        (q[:, 1, None, None] + yy).reshape(-1, size).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    ).reshape(len(p), size, size)
    offsets = np.float32(
        [(x, y) for y in range(-radius, radius + 1) for x in range(-radius, radius + 1)]
    )
    correlations = []
    for sigma in [0.6, 1.2, 2.0]:
        source_image = cv2.GaussianBlur(ga, (0, 0), sigma)
        source = cv2.remap(
            source_image,
            xy[:, :, 0].reshape(-1, 9).astype(np.float32),
            xy[:, :, 1].reshape(-1, 9).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        ).reshape(len(p), 81)
        source -= source.mean(1, keepdims=True)
        source /= np.sqrt((source * source).sum(1, keepdims=True) + 1e-6)
        score = []
        for dx, dy in offsets.astype(int):
            patch = (
                target[:, radius + dy : radius + dy + 9, radius + dx : radius + dx + 9]
                .reshape(len(p), 81)
                .copy()
            )
            patch -= patch.mean(1, keepdims=True)
            patch /= np.sqrt((patch * patch).sum(1, keepdims=True) + 1e-6)
            score.append((source * patch).sum(1))
        correlations.append(np.stack(score, 1))
    scores = np.mean(correlations, axis=0)
    best = scores.argmax(1)
    correction = offsets[best].copy()
    peak = scores[np.arange(len(p)), best]
    side = radius * 2 + 1
    for axis, step in [(0, 1), (1, side)]:
        center = best % side if axis == 0 else best // side
        good = (center > 0) & (center < side - 1)
        ids = np.flatnonzero(good)
        left = scores[ids, best[ids] - step]
        right = scores[ids, best[ids] + step]
        middle = peak[ids]
        denom = left - 2 * middle + right
        delta = np.where(
            denom < -1e-5, 0.5 * (left - right) / np.minimum(-1e-5, denom), 0
        )
        correction[ids, axis] += np.clip(delta, -0.5, 0.5)
    distant = np.linalg.norm(offsets[None] - offsets[best, None], axis=-1) > 1.5
    second = np.where(distant, scores, -2).max(1)
    margin = peak - second
    return q + correction, peak, margin


def fit(p, q, weight, H):
    if len(p) < 8:
        return H
    S = np.array([[1 / 256, 0, -1], [0, 1 / 256, -1], [0, 0, 1]], float)
    Si = np.linalg.inv(S)
    pn = p / 256 - 1
    qn = q / 256 - 1
    x, y = pn.T
    u, v = qn.T
    zero = np.zeros(len(p))
    one = np.ones(len(p))
    A = np.stack(
        [
            np.stack([x, y, one, zero, zero, zero, -u * x, -u * y], 1),
            np.stack([zero, zero, zero, x, y, one, -v * x, -v * y], 1),
        ],
        1,
    ).reshape(-1, 8)
    target = qn.reshape(-1)
    initial = S @ H @ Si
    initial /= initial[2, 2]
    prior = initial.ravel()[:8]
    result = H
    for _ in range(4):
        residual = np.linalg.norm(project(p, result) - q, axis=1)
        w = (weight / (1 + (residual / 2) ** 2)).repeat(2)
        matrix = A.T @ (A * w[:, None]) + np.eye(8) * 1e-5
        right = A.T @ (target * w) + 1e-5 * prior
        try:
            theta = np.linalg.solve(matrix, right)
        except np.linalg.LinAlgError:
            return H
        result = Si @ np.r_[theta, 1].reshape(3, 3) @ S
        result /= result[2, 2]
    return result


def local_correlations(a, b, p, q, H):
    n = len(p)
    if not n:
        return np.zeros((0, 75), np.float32)
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    hp = project(p, H)
    den = p[:, 0] * H[2, 0] + p[:, 1] * H[2, 1] + H[2, 2]
    jac = np.stack(
        [
            (H[0, 0] - hp[:, 0] * H[2, 0]) / den,
            (H[0, 1] - hp[:, 0] * H[2, 1]) / den,
            (H[1, 0] - hp[:, 1] * H[2, 0]) / den,
            (H[1, 1] - hp[:, 1] * H[2, 1]) / den,
        ],
        1,
    ).reshape(-1, 2, 2)
    good = np.isfinite(jac).all((1, 2)) & (np.abs(np.linalg.det(jac)) > 0.05)
    jac[~good] = np.eye(2)
    inverse = np.linalg.inv(jac)
    inverse = np.clip(inverse, -3, 3)
    offsets = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), -1).reshape(
        -1, 2
    )
    xy = p[:, None] + np.einsum("nij,kj->nki", inverse, offsets)
    bx, by = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7))
    xx = q[:, 0, None, None] + bx
    yy = q[:, 1, None, None] + by
    target = cv2.remap(
        gb,
        xx.reshape(n * 13, 13).astype(np.float32),
        yy.reshape(n * 13, 13).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    ).reshape(n, 13, 13)
    results = []
    for sigma in [0.0, 1.2, 2.0]:
        image = cv2.GaussianBlur(ga, (0, 0), sigma) if sigma else ga
        source = cv2.remap(
            image,
            xy[:, :, 0].reshape(n * 9, 9).astype(np.float32),
            xy[:, :, 1].reshape(n * 9, 9).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        ).reshape(n, 81)
        source = source - source.mean(1, keepdims=True)
        source /= np.sqrt((source * source).sum(1, keepdims=True) + 1e-6)
        scores = []
        for dx, dy in OFFSETS.astype(int):
            patch = target[:, 2 + dy : 11 + dy, 2 + dx : 11 + dx].reshape(n, 81)
            patch = patch - patch.mean(1, keepdims=True)
            patch /= np.sqrt((patch * patch).sum(1, keepdims=True) + 1e-6)
            scores.append((source * patch).sum(1))
        results.append(np.stack(scores, 1))
    return np.concatenate(results, 1).astype(np.float32)


def weighted_homography(d, correction, logit, alpha=1.0, power=1.0):
    p = d["p"].double() / 256 - 1
    q = (d["q"] + alpha * correction).double() / 256 - 1
    x, y = p.unbind(-1)
    u, v = q.unbind(-1)
    zero = torch.zeros_like(x)
    one = torch.ones_like(x)
    A = torch.stack(
        [
            torch.stack([x, y, one, zero, zero, zero, -u * x, -u * y], -1),
            torch.stack([zero, zero, zero, x, y, one, -v * x, -v * y], -1),
        ],
        2,
    ).flatten(1, 2)
    target = q.flatten(1)
    weight = ((0.1 + 0.9 * logit.sigmoid()) ** power * d["mask"]).double()
    w = weight.repeat_interleave(2, 1)
    S = p.new_tensor([[1 / 256, 0, -1], [0, 1 / 256, -1], [0, 0, 1]])
    Si = torch.linalg.inv(S)
    initial = S @ d["H0"].double() @ Si
    initial = initial / initial[:, 2:3, 2:3]
    theta0 = initial.flatten(1)[:, :8]
    matrix = A.transpose(1, 2) @ (A * w[:, :, None])
    right = (A.transpose(1, 2) @ (target * w)[:, :, None]).squeeze(-1)
    prior = 1e-4
    theta = torch.linalg.solve(
        matrix + prior * torch.eye(8, device=p.device, dtype=p.dtype)[None],
        right + prior * theta0,
    )
    norm = torch.cat([theta, theta.new_ones((len(theta), 1))], 1).reshape(-1, 3, 3)
    H = Si @ norm @ S
    H = H / H[:, 2:3, 2:3]
    valid = (d["mask"].sum(1) >= 8) & d["usable"].bool()
    return torch.where(valid[:, None, None], H, d["H0"].double())


def guarded_blend(H, H0, blend=1.0):
    if not np.isfinite(H0).all():
        return None, False
    if H is None or not np.isfinite(H).all():
        return H0.copy(), False
    H = H / H[2, 2]
    candidate = (1 - blend) * H0 + blend * H
    candidate /= candidate[2, 2]
    corners = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
    if (
        np.max(
            np.linalg.norm(project(corners, candidate) - project(corners, H0), axis=1)
        )
        > 3
    ):
        return H0.copy(), False
    return candidate, True


def estimate(p, q):
    if len(p) < 4:
        return None, np.zeros(len(p), bool)
    H, inliers = cv2.findHomography(
        np.float32(p), np.float32(q), cv2.RANSAC, 3, maxIters=2000, confidence=0.995
    )
    if H is None or not np.isfinite(H).all():
        return None, np.zeros(len(p), bool)
    return H, inliers.ravel() > 0
