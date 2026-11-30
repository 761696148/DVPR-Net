"""Two-image inference with dual-verified registration and photometric residual fusion."""

from pathlib import Path

import cv2
import numpy as np
import torch

from .alignment import register as refine
from .backbones import Backbones, semantic_readers
from .geometry import estimate
from .photometry import evidence_features
from .preparation import prepare
from .readers import EvidenceHead, ResidualChange, margins
from .registration_base import register as initial_registration
from .weighting import CorrespondenceWeights

BATCH_SIZE = 4
RELIABLE_THRESHOLD = -2.0
WEAK_THRESHOLD = -0.25
SEED_THRESHOLDS = {42: (0.8, 0.7, 0.55), 123: (0.7, 0.7, 0.7), 2026: (0.7, 0.7, 0.55)}


def load_model(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.cuda().eval()


@torch.inference_mode()
def semantic_score(readers, items):
    views = [margins(readers, items)[:, :2].mean(1)]
    for axes in ((0,), (1,), (0, 1)):
        tensor_axes = tuple(axis + 1 for axis in axes)
        flipped = [
            (
                np.flip(a, axes).copy(),
                np.flip(b, axes).copy(),
                np.flip(p, tensor_axes).copy(),
            )
            for a, b, p in items
        ]
        scores = margins(readers, flipped)[:, :2].mean(1)
        views.append(scores.flip(tensor_axes))
    values = torch.stack(views)
    return values.mean(0) - 0.25 * values.std(0, unbiased=False)


class DVPRNet:
    """Load v14 once and predict changes for pairs of RGB uint8 images."""

    def __init__(self, upstream, weights, seed=42):
        if not torch.cuda.is_available():
            raise RuntimeError("DVPR-Net requires a CUDA-enabled PyTorch installation.")
        if seed not in SEED_THRESHOLDS:
            raise ValueError(f"Choose a reader seed from {tuple(SEED_THRESHOLDS)}.")
        weights = Path(weights)
        seed_path = weights / f"seed{seed}"
        self.backbones = Backbones(upstream, weights)
        self.adapter = load_model(
            CorrespondenceWeights(False), weights / "visual_adapter.pt"
        )
        bit, changeformer = semantic_readers(upstream)
        models = (bit, changeformer, ResidualChange())
        names = ("BIT", "ChangeFormer", "ResidualChange")
        filenames = ("bit.pt", "changeformer.pt", "residual_change.pt")
        self.readers = {
            name: (load_model(model, seed_path / filename), threshold)
            for name, model, filename, threshold in zip(
                names, models, filenames, SEED_THRESHOLDS[seed]
            )
        }
        self.head = load_model(EvidenceHead(), seed_path / "evidence_head.pt")

    @torch.inference_mode()
    def predict(self, a, b):
        """Return the A-to-B homography, weak-fit flag, and boolean mask on B's grid."""
        if (
            a.shape != (512, 512, 3)
            or b.shape != a.shape
            or a.dtype != np.uint8
            or b.dtype != np.uint8
        ):
            raise ValueError("Expected two 512 x 512 x 3 RGB uint8 images.")
        dual = initial_registration((a, b), self.backbones, self.adapter)
        p, q = self.backbones.sparse_matches(a, b)
        cv2.setRNGSeed(2026)
        xfeat, _ = estimate(p, q)
        first, route = refine(a, b, dual, xfeat)
        h, aligned, planes, weak = prepare(a, b, first, dual, route)
        items = [(aligned, b, planes)] * BATCH_SIZE
        if weak:
            mask = semantic_score(self.readers, items)[0] > WEAK_THRESHOLD
        else:
            raw = margins(self.readers, items)[0]
            base = (
                sum(value * weight for value, weight in zip(raw, (0.35, 0.45, 0.2)))
                - 0.5
            )
            features = np.stack([evidence_features(aligned, b)] * BATCH_SIZE)
            residual = self.head(torch.from_numpy(features).cuda()).clamp(-18, 18)[0]
            weight = 0.85
            mask = (1 - weight) * base + weight * residual > RELIABLE_THRESHOLD
        return h, weak, mask.cpu().numpy()
