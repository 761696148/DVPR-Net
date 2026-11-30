"""Load the upstream implementations and caller-supplied checkpoints."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


@contextmanager
def import_root(root, package):
    """Keep upstream top-level packages from replacing the caller's imports."""
    if not root.is_dir():
        raise FileNotFoundError(f"Missing upstream checkout: {root}")

    def belongs(name):
        return name == package or name.startswith(package + ".")

    saved = {
        name: module for name, module in sys.modules.copy().items() if belongs(name)
    }
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path.remove(str(root))
        for name in list(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(saved)


class LegacyCheckpointMetadata:
    """Inert placeholder for a trainer callback referenced by the public checkpoint."""


class Backbones:
    def __init__(self, upstream, weights):
        upstream = Path(upstream).resolve()
        weights = Path(weights)
        with import_root(upstream / "XFeat", "modules"):
            from modules.xfeat import XFeat

            self.xfeat = XFeat(weights=None, top_k=2048)
            xfeat_state = torch.load(
                upstream / "XFeat" / "weights" / "xfeat.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.xfeat.net.load_state_dict(xfeat_state)
            dense_encoder = XFeat(weights=None).net
        with import_root(upstream / "RoMa", "romatch"):
            from romatch import tiny_roma_v1_outdoor

            roma_state = torch.load(
                weights / "tiny_roma.pth", map_location="cpu", weights_only=True
            )
            self.roma = tiny_roma_v1_outdoor(
                device="cuda", weights=roma_state, xfeat=dense_encoder
            ).eval()
        with import_root(upstream / "EfficientLoFTR", "src"):
            from src.loftr import LoFTR, full_default_cfg, reparameter

            efficient = LoFTR(config=deepcopy(full_default_cfg))
            metadata = (
                LegacyCheckpointMetadata,
                "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
            )
            with torch.serialization.safe_globals([metadata]):
                state = torch.load(
                    weights / "efficient_loftr.ckpt",
                    map_location="cpu",
                    weights_only=True,
                )
            efficient.load_state_dict(state["state_dict"])
            self.efficient = reparameter(efficient).eval().cuda()

    @torch.inference_mode()
    def sparse_matches(self, a, b):
        def tensor(image):
            return (
                torch.from_numpy(image.transpose(2, 0, 1).copy()).cuda().float()[None]
                / 255
            )

        p, q = self.xfeat.match_xfeat(tensor(a), tensor(b), top_k=2048)
        return tuple(
            value.cpu().numpy() if torch.is_tensor(value) else value for value in (p, q)
        )

    @torch.inference_mode()
    def efficient_matches(self, a, b):
        data = {}
        for key, image in (("image0", a), ("image1", b)):
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            data[key] = torch.from_numpy(gray)[None, None].cuda().float() / 255
        self.efficient(data)
        return tuple(data[key].cpu().numpy() for key in ("mkpts0_f", "mkpts1_f"))


def semantic_readers(upstream):
    upstream = Path(upstream).resolve()
    with import_root(upstream / "BIT", "models"):
        from models.networks import BASE_Transformer

        bit = BASE_Transformer(
            input_nc=3,
            output_nc=2,
            token_len=4,
            resnet_stages_num=4,
            with_pos="learned",
            enc_depth=1,
            dec_depth=8,
        )
    with import_root(upstream / "ChangeFormer", "models"):
        from models.ChangeFormer import ChangeFormerV6

        changeformer = ChangeFormerV6(input_nc=3, output_nc=2, embed_dim=256)
    return bit, changeformer
