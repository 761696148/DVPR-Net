"""Fetch the upstream checkouts and apply their small import compatibility patches."""

import argparse
from pathlib import Path
import subprocess

SOURCES = {
    "XFeat": (
        "verlab/accelerated_features",
        "e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
    ),
    "RoMa": ("Parskatt/RoMa", "77f8d68803526dcddfd9b7a46bc76125bdc25f15"),
    "EfficientLoFTR": (
        "zju3dv/EfficientLoFTR",
        "07e9c1401e71e9c556b1fda9d86d060af36ba176",
    ),
    "BIT": ("justchenhao/BIT_CD", "adcd7aea6f234586ffffdd4e9959404f96271711"),
    "ChangeFormer": ("wgcban/ChangeFormer", "afd1b7ed640aa265a2c730de958416ae7356a2f9"),
}
PATCH_ROOT = Path(__file__).resolve().parent / "patches"


def git(*args, cwd=None, capture_output=False):
    return subprocess.run(
        ("git", *args), cwd=cwd, check=True, capture_output=capture_output, text=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("upstream"))
    target = parser.parse_args().out.resolve()
    target.mkdir(parents=True, exist_ok=True)
    for name, (source, revision) in SOURCES.items():
        folder = target / name
        if not folder.exists():
            git(
                "clone",
                "--no-checkout",
                f"https://github.com/{source}.git",
                str(folder),
            )
            git("checkout", "--detach", revision, cwd=folder)
        head = git("rev-parse", "HEAD", cwd=folder, capture_output=True).stdout.strip()
        if head != revision:
            raise RuntimeError(f"{name}: expected revision {revision}, found {head}")
        patch = PATCH_ROOT / (name + ".patch")
        if patch.is_file():
            try:
                git(
                    "apply",
                    "--reverse",
                    "--check",
                    str(patch),
                    cwd=folder,
                    capture_output=True,
                )
            except subprocess.CalledProcessError:
                git("apply", str(patch), cwd=folder)


if __name__ == "__main__":
    main()
