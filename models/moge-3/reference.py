# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch==2.7.*",
#     "huggingface_hub",
#     "pillow",
#     "numpy<2.4",
#     # The model's geometry helpers import these two, which the network itself does not use.
#     "opencv-python-headless",
#     "scipy",
# ]
# ///
"""Run the authors' PyTorch model on an example picture, for two grids of tokens, for `export.py`'s check. Also save
the model's weights, as `w/NAME`.

MoGe-3 is MoGe-2's network with other weights and a depth refiner, which is left out.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned


def main() -> None:
    code = pinned.unpacked(HERE, "MoGe")
    sys.path.insert(0, str(code))
    # Only the camera fitting uses utils3d.
    sys.modules["utils3d"] = types.ModuleType("utils3d")
    from moge.model.v2 import MoGeModel

    held = torch.load(HERE / "weights" / "model.pt", map_location="cpu", weights_only=True)
    settings, weights = (
        {name: value for name, value in held[part].items() if not name.startswith("refiner")}
        for part in ("model_config", "model")
    )
    # The points are (x / z, y / z, log z), which the authors' older class takes as a setting.
    model = MoGeModel(**settings | {"remap_output": "exp"})
    model.load_state_dict(weights)
    model.eval()
    out = {f"w/{name}": value.float().numpy() for name, value in weights.items()}
    picture = Image.open(code / "example_images" / "01_HouseIndoor.jpg").convert("RGB")
    for rows, cols in ((42, 42), (32, 56)):
        image = np.asarray(picture.resize((cols * 16, rows * 16), Image.Resampling.LANCZOS), np.float32) / 255
        with torch.inference_mode():
            output = model(torch.from_numpy(image).permute(2, 0, 1)[None], num_tokens=rows * cols)
        out[f"{rows}x{cols}/image"] = image
        out |= {f"{rows}x{cols}/{name}": value[0].numpy() for name, value in output.items()}
    np.savez(sys.argv[1], **out)


if __name__ == "__main__":
    main()
