"""Prepare registered or native images based on photometric fit."""

import cv2
import numpy as np

from .photometry import features


def prepare(a, b, initial, dual, route):
    aa = cv2.warpPerspective(a, initial, (512, 512))
    planes, err = features(aa, b)
    weak = route == "identity_low_evidence" or err > 3.0
    h = initial
    if (
        (route == "identity_low_evidence" or err > 1.0)
        and dual is not None
        and np.isfinite(dual).all()
    ):
        h = dual
        if not weak:
            aa = cv2.warpPerspective(a, h, (512, 512))
            planes, _ = features(aa, b)
    if weak:
        aa = a
        planes, _ = features(a, b)
    return h, aa, planes, weak
