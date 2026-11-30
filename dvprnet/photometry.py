"""Estimate a global exposure/blur model from reliable image pixels."""

import cv2
import numpy as np


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)


def fit_exposure(x, y):
    # A few trimmed fits suppress newly darkened cracks, borders and occluders.
    use = np.ones(len(x), bool)
    for _ in range(3):
        u, v = x[use], y[use]
        mx, my = u.mean(), v.mean()
        gain = np.clip(np.mean((u - mx) * (v - my)) / (np.var(u) + 0.01), 0.15, 3.5)
        bias = my - gain * mx
        errors = np.abs(y - (gain * x + bias))
        use = errors <= max(1.0, np.quantile(errors, 0.83))
    return gain, bias, float(np.median(errors))


def features(a, b):
    a, b = gray(a), gray(b)
    # Sample an interior grid and omit flat fields when fitting the transfer.
    sample = np.s_[8:-8:4, 8:-8:4]
    detail = abs(b - cv2.blur(b, (7, 7)))[sample]
    valid = (a[sample] > 2) & (detail > 0.12)
    if valid.sum() < 64:
        valid = np.ones_like(valid)
    y = b[sample][valid]
    best = None
    for sigma in (0.0, 0.65, 1.25, 2.0):
        blurred = cv2.GaussianBlur(a, (0, 0), sigma) if sigma else a
        gain, bias, err = fit_exposure(blurred[sample][valid], y)
        if best is None or err < best[0]:
            best = err, blurred, gain, bias
    err, blurred, gain, bias = best
    residual = blurred * gain + bias - b
    detail = b - cv2.blur(b, (15, 15))
    contrast = a - cv2.blur(a, (15, 15))
    # Int8 storage preserves sub-gray-level detail around zero at low disk cost.
    channels = (residual * 4, residual, detail * 2, contrast * 2, b - 128, a - 128)
    planes = np.stack(
        [np.rint(np.clip(v, -127, 127)).astype(np.int8) for v in channels]
    )
    return planes, err


def evidence_features(a, b):
    a, b = gray(a), gray(b)
    sample = np.s_[12:-12:5, 12:-12:5]
    texture = np.abs(b - cv2.blur(b, (9, 9)))[sample]
    keep = (a[sample] > 4) & (texture > 0.2)
    if keep.sum() < 64:
        keep = np.ones_like(keep)
    vals = b[sample][keep]
    best = None
    for sigma in (0.0, 0.6, 1.0, 1.2, 1.6, 2.0, 2.5):
        source = cv2.GaussianBlur(a, (0, 0), sigma) if sigma else a
        gain, bias, err = fit_exposure(source[sample][keep], vals)
        if best is None or err < best[0]:
            best = err, sigma, source, gain, bias
    err, sigma, source, gain, bias = best
    r = source * gain + bias - b
    # Preserve low contrast evidence and also represent the fractional darkening.
    rel = r / np.maximum(source * gain, 6.0)
    local = cv2.GaussianBlur(r, (0, 0), 1.0)
    span = cv2.dilate(b, np.ones((5, 5), np.uint8)) - cv2.erode(
        b, np.ones((5, 5), np.uint8)
    )
    channels = (
        r * 5,
        rel * 180,
        (r - local) * 12,
        local * 4,
        span * 2,
        source * 0.6 - 48,
        np.full_like(r, sigma * 40),
        np.full_like(r, min(12, err) * 10),
    )
    return np.rint(np.clip(channels, -127, 127)).astype(np.int8)
