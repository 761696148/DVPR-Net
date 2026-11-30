# DVPR-Net v14

DVPR-Net uses two RGB images of a surface to estimate a reference-to-target
homography and detect crack changes on the target image grid. The inference
pipeline combines dual-verified registration, multi-candidate photometric
refinement, and a dual-scale residual head with a four-view semantic fallback.

## Setup

Use Python 3.12, Git, and a CUDA-capable GPU. Install compatible CUDA builds
of PyTorch (2.6 or later) and torchvision following the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).

```sh
python -m pip install -r requirements.txt
python setup_upstream.py --out upstream
```

The setup script fetches the pinned upstream implementations of
[XFeat](https://github.com/verlab/accelerated_features),
[RoMa](https://github.com/Parskatt/RoMa),
[EfficientLoFTR](https://github.com/zju3dv/EfficientLoFTR),
[BIT](https://github.com/justchenhao/BIT_CD), and
[ChangeFormer](https://github.com/wgcban/ChangeFormer). Their respective terms
apply to their code and model files.

## Checkpoints

Supply the following files in the directory passed to `--weights`.

| File | Checkpoint |
| --- | --- |
| `tiny_roma.pth` | [Tiny RoMa v1 outdoor](https://github.com/Parskatt/storage/releases/download/roma/tiny_roma_v1_outdoor.pth) |
| `efficient_loftr.ckpt` | `eloftr_outdoor.ckpt` from the [EfficientLoFTR pretrained model section](https://github.com/zju3dv/EfficientLoFTR#pre-trained-models) |
| `visual_adapter.pt` | DVPR-Net dense correspondence adapter |
| `seed42/bit.pt` | BIT reader trained for crack-change detection |
| `seed42/changeformer.pt` | ChangeFormer reader trained for crack-change detection |
| `seed42/residual_change.pt` | DVPR-Net six-channel residual reader |
| `seed42/evidence_head.pt` | DVPR-Net v14 dual-scale residual head |

This is a source-code release. Full inference requires the task-specific
checkpoints listed above. The XFeat checkpoint is supplied by its upstream
checkout. Use `--seed 123` or `--seed 2026` only with the corresponding reader
and residual checkpoints under `seed123/` or `seed2026/`.

## Run inference

Supply a reference image and a target image, each 512 x 512 pixels.

```sh
python -m dvprnet --a reference.png --b target.png --upstream upstream --weights weights --out output
```

The command writes `registration.json` with the homography and the selected
photometric branch flag, and `change.png` with the binary change mask on the
target image grid. Use `python -m dvprnet --help` for all arguments.
