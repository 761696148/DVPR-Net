"""Run DVPR-Net inference on two RGB images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .inference import DVPRNet, RELIABLE_THRESHOLD, SEED_THRESHOLDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="Reference RGB image")
    parser.add_argument("--b", type=Path, required=True, help="Target RGB image")
    parser.add_argument(
        "--upstream", type=Path, required=True, help="Upstream checkout directory"
    )
    parser.add_argument(
        "--weights", type=Path, required=True, help="Checkpoint directory"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEED_THRESHOLDS,
        default=42,
        help="Reader checkpoint seed",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    images = []
    for path in (args.a, args.b):
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))
    h, weak, mask = DVPRNet(args.upstream, args.weights, args.seed).predict(*images)
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype("uint8") * 255).save(args.out / "change.png")
    record = {
        "H_A_to_B": h.tolist(),
        "weak": bool(weak),
        "seed": args.seed,
        "reliable_cut": RELIABLE_THRESHOLD,
    }
    (args.out / "registration.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
