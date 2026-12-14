# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.9.*", "numpy<2.4", "einops", "yacs", "trimesh"]
# ///
"""Run the authors' two networks in PyTorch on 100,000 points of a torus's surface, for `export.py`'s check. Save the
points, the networks' planes for them, and the checkpoint arrays the networks read.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
import trimesh

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned


def scatter_mean(src, index, out):
    """Replaces `torch_scatter.scatter_mean`, along the last axis."""
    index = index.expand_as(src)
    count = torch.zeros_like(out).scatter_add_(-1, index, torch.ones_like(src))
    return out.scatter_add_(-1, index, src) / count.clamp(min=1)


def main() -> None:
    # torch_scatter has no build for this machine, and dnnlib_util reads from cloud storage.
    sys.modules["torch_scatter"] = types.SimpleNamespace(scatter_mean=scatter_mean, scatter_max=None)
    tools = types.SimpleNamespace(ScopedTorchProfiler=None, printarr=None)
    sys.modules["partfield.model.PVCNN.dnnlib_util"] = tools
    sys.path.insert(0, str(pinned.unpacked(HERE, "PartField")))
    from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder
    from partfield.model.triplane import TriplaneTransformer
    from yacs.config import CfgNode

    # From the authors' `configs/final/demo.yaml`
    unet = {"depth": 3, "enabled": True, "rolled": True, "use_3d_aware": True, "start_hidden_channels": 32}
    points = {"point_encoder_type": "pvcnn", "use_point_scatter": True, "z_triplane_channels": 256}
    points |= {"z_triplane_resolution": 128, "unet_cfg": unet | {"use_initial_conv": False}}
    settings = CfgNode({"triplane_channels_low": 128, "triplane_channels_high": 512, "pvcnn": points})
    # The checkpoint also stores the authors' settings, as a yacs node.
    with torch.serialization.safe_globals([CfgNode]):
        held = torch.load(HERE / "weights" / "model_objaverse.ckpt", map_location="cpu", weights_only=True)
    held = held["state_dict"]
    encoder = TriPlanePC2Encoder(settings.pvcnn, device="cpu", shape_min=-1, shape_length=2, use_2d_feat=False)
    transformer = TriplaneTransformer(
        input_dim=settings.triplane_channels_low * 2,
        transformer_dim=1024,
        transformer_layers=6,
        transformer_heads=8,
        triplane_low_res=32,
        triplane_high_res=128,
        triplane_dim=settings.triplane_channels_high,
    )
    out = {}
    for prefix, network in (("pvcnn.", encoder), ("triplane_transformer.", transformer)):
        part = {name.removeprefix(prefix): value for name, value in held.items() if name.startswith(prefix)}
        network.load_state_dict(part)
        out |= {prefix + name: value.numpy() for name, value in part.items()}
        network.eval()

    mesh = trimesh.creation.torus(0.6, 0.25)
    mesh.vertices *= 1.8 / np.ptp(mesh.vertices, axis=0).max()
    points = trimesh.sample.sample_surface(mesh, 100000, seed=0)[0].astype(np.float32)
    with torch.no_grad():
        given = torch.from_numpy(points)[None]
        planes = transformer(encoder(given, given))
    np.savez(sys.argv[1], points=points, part=planes[0, :, 64:].numpy(), **out)


if __name__ == "__main__":
    main()
