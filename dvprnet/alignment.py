"""Image-only pose selection and robust direct homography refinement in the target frame."""

import cv2
import numpy as np

from .photometry import gray


def project(points, matrix):
    return cv2.perspectiveTransform(
        points.reshape(-1, 1, 2).astype(np.float64), matrix
    ).reshape(-1, 2)


class Alignment:
    def __init__(self, a, b):
        self.a, self.b = gray(a), gray(b)
        yy, xx = np.mgrid[12:500:4, 12:500:4]
        variance = cv2.blur(self.b**2, (9, 9)) - cv2.blur(self.b, (9, 9)) ** 2
        energy = variance[yy, xx]
        keep = energy >= max(0.35, np.quantile(energy, 0.35))
        self.y, self.x = yy[keep], xx[keep]
        self.target = self.b[self.y, self.x]
        self.scale = np.array(
            [[256.0, 0.0, 256.0], [0.0, 256.0, 256.0], [0.0, 0.0, 1.0]]
        )
        self.corners = np.array([[0, 0], [511, 0], [0, 511], [511, 511]])
        self.target_smooth = cv2.GaussianBlur(self.b, (0, 0), 2.0)

    def evidence(self, h):
        if (
            h is None
            or not np.isfinite(h).all()
            or np.max(abs(project(self.corners, h) - self.corners)) > 160
        ):
            return -1.0
        a = cv2.warpPerspective(self.a, h, (512, 512))
        # Normalize per block so local texture contributes even under exposure changes.
        a = cv2.GaussianBlur(a, (0, 0), 2.0)
        roi = np.s_[32:480:2, 32:480:2]

        def blocks(im):
            v = im[roi].reshape(7, 32, 7, 32).transpose(0, 2, 1, 3).reshape(49, -1)
            return v - v.mean(1, keepdims=True)

        p, q = blocks(a), blocks(self.target_smooth)
        denom = np.sqrt((p * p).mean(1) * (q * q).mean(1))
        use = denom > 0.5
        if use.sum() < 5:
            return -1.0
        return float(np.median(((p * q).mean(1) / (denom + 0.001))[use]))

    def fit(self, h, sigma=None):
        # Interpolate first, then match the observed target blur.
        a = cv2.warpPerspective(self.a, h, (512, 512))
        best = None
        for s in (0.0, 0.6, 1.2, 2.0) if sigma is None else (sigma,):
            im = cv2.GaussianBlur(a, (0, 0), s) if s else a
            u, v = im[self.y, self.x], self.target
            mask = u > 2
            if mask.sum() < 64:
                continue
            for _ in range(3):
                x, y = u[mask], v[mask]
                gain = np.clip(
                    np.mean((x - x.mean()) * (y - y.mean())) / (np.var(x) + 1e-4),
                    0.1,
                    4,
                )
                bias = np.median(y - gain * x)
                residual = gain * u + bias - v
                mask = (
                    np.abs(residual) <= max(0.75, np.quantile(np.abs(residual), 0.8))
                ) & (u > 2)
                if mask.sum() < 64:
                    break
            cost = np.mean(
                np.minimum(
                    np.abs(residual), max(1.0, np.quantile(np.abs(residual), 0.80))
                )
            )
            if best is None or cost < best[0]:
                best = cost, s, gain, im, residual
        return best

    def refine(self, h):
        state = self.fit(h)
        for _ in range(7):
            if state is None:
                break
            cost, sigma, gain, im, residual = state
            gx = (
                gain
                * cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)[self.y, self.x]
            )
            gy = (
                gain
                * cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)[self.y, self.x]
            )
            x, y = (self.x - 256) / 256, (self.y - 256) / 256
            rad = -(gx * x + gy * y)
            jac = np.column_stack(
                (gx * x, gx * y, gx, gy * x, gy * y, gy, rad * x, rad * y)
            )
            # Cauchy weighting suppresses local changes, glare and occlusion.
            scale = max(0.5, np.median(abs(residual)) * 1.4826)
            w = 1 / (1 + (residual / (2 * scale)) ** 2)
            weighted = jac.T * w
            delta = np.linalg.solve(
                weighted @ jac + np.eye(8) * 0.1, weighted @ residual
            )
            if not np.isfinite(delta).all() or np.linalg.norm(delta) < 0.001:
                break
            for step in (1.0, 0.5):
                dh = np.eye(3)
                dh.flat[:8] += delta * (step / 256)
                trial = self.scale @ dh @ np.linalg.inv(self.scale) @ h
                trial /= trial[2, 2]
                if (
                    np.max(abs(project(self.corners, trial) - project(self.corners, h)))
                    > 8
                ):
                    continue
                new = self.fit(trial, sigma)
                if new is not None and new[0] < cost:
                    state, h = new, trial
                    break
            else:
                break
        return h


def register(a, b, dual, xfeat):
    fitting = Alignment(a, b)
    choices = (("identity", np.eye(3)), ("dual", dual), ("xfeat", xfeat))
    scores = np.array([fitting.evidence(h) for _, h in choices])
    index = int(scores.argmax())
    if scores[index] < 0.55 or len(fitting.x) < 64:
        return np.eye(3), "identity_low_evidence"
    route, h = choices[index]
    if route == "identity" and scores[0] > 0.99999:
        return h, route
    return fitting.refine(h), route
