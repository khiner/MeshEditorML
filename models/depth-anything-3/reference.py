# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["torch>=2.8", "numpy", "einops", "addict", "safetensors"]
# ///
"""Run upstream's PyTorch backbone and depth head on fixed images, on the CPU in float32, for `export.py`'s check."""

import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned
from standalone.checks import drawing

SIZES = ((504, 504), (280, 504))  # (height, width), two of the sizes `export.py` traces
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


def network(weights: Path):
    src = pinned.unpacked(HERE, "Depth-Anything-3") / "src"
    sys.path.insert(0, str(src))
    # Register the packages by hand to skip `model/__init__.py`, which imports the whole application.
    for name in ("depth_anything_3", "depth_anything_3.model"):
        package = types.ModuleType(name)
        package.__path__ = [str(src / name.replace(".", "/"))]
        sys.modules[name] = package
    from depth_anything_3.model.dinov2.dinov2 import DinoV2
    from depth_anything_3.model.dualdpt import DualDPT

    # From upstream's configs/da3-base.yaml
    start = 4
    modules = {
        "backbone": DinoV2(
            "vitb", out_layers=[5, 7, 9, 11], alt_start=start, qknorm_start=start, rope_start=start, cat_token=True
        ),
        "head": DualDPT(dim_in=2 * 768, output_dim=2, features=128, out_channels=[96, 192, 384, 768]),
    }
    state = load_file(weights)
    for part, module in modules.items():
        own = {k.removeprefix(f"model.{part}."): v for k, v in state.items() if k.startswith(f"model.{part}.")}
        # The checkpoint stores three of the four identical ray-branch output layers as aliases of the first.
        missing, unexpected = module.load_state_dict(own, strict=False)
        assert not unexpected and all("output_conv2_aux" in k for k in missing), (missing, unexpected)
        module.eval()
    return modules


def main() -> None:
    backbone, head = network(HERE / "weights" / "model.safetensors").values()
    out = {}
    with torch.no_grad():
        for height, width in SIZES:
            image = drawing(height, width)
            x = ((torch.from_numpy(image) - MEAN) / STD).permute(2, 0, 1)[None, None]  # (B, S, 3, H, W)
            features, _ = backbone(x)
            result = head(features, height, width, patch_start_idx=0)
            key = f"{height}x{width}"
            out[f"{key}/image"] = image
            out[f"{key}/depth"] = result["depth"][0, 0].numpy()
    np.savez(sys.argv[1], **out)


if __name__ == "__main__":
    main()
