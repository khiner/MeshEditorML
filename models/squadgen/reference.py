# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch==2.7.*",
#     "torchdiffeq",
#     "omegaconf",
#     "einops",
#     "timm",
#     "trimesh",
#     "scikit-learn",
#     "scipy",
#     "pymeshlab",
#     "xatlas",
#     "point-cloud-utils",
#     "safetensors",
#     "opencv-python-headless",
#     "matplotlib",
#     "h5py",
#     "numpy<2.4",
# ]
# ///
"""Run the authors' networks in PyTorch on the sample duck of their QuadTools, for `export.py`'s check. Save the
sampled points, a starting latent, the flow model's velocity from it, and the decoder's fields at some query points.
"""

import argparse
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned


def farthest(pos: torch.Tensor, batch: torch.Tensor, ratio: float, random_start: bool = False) -> torch.Tensor:
    """Replaces `torch_cluster.fps`, which has no build for this machine, for one batch from the first point."""
    count = int(round(ratio * pos.shape[0]))
    chosen = torch.zeros(count, dtype=torch.long)
    nearest = torch.full((pos.shape[0],), float("inf"))
    for i in range(1, count):
        nearest = torch.minimum(nearest, ((pos - pos[chosen[i - 1]]) ** 2).sum(-1))
        chosen[i] = int(nearest.argmax())
    return chosen


def stubbed() -> None:
    cluster = types.ModuleType("torch_cluster")
    cluster.fps = farthest
    sys.modules["torch_cluster"] = cluster
    # No build for this machine, and only the training code calls them.
    for name in ("ocnn", "ocnn.octree", "nvdiffrast", "nvdiffrast.torch"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["ocnn.octree"].Octree = object


def main() -> None:
    weights = HERE / "weights" / "ckpts"
    mesh = pinned.unpacked(HERE, "QuadTools4SquadGen", "weights/quadtools") / "samples" / "duck_tri.ply"
    stubbed()
    sys.path.insert(0, str(pinned.unpacked(HERE, "SQuadGen")))
    import infer_sqdiffuse as script
    from squadgen.network.models_sit import StackedRandomGenerator
    from squadgen.util.util import spatial_smoothing

    args = argparse.Namespace(
        model_config=str(weights / "sqdiffuse.yaml"),
        model_pth=str(weights / "sqdiffuse.safetensors"),
        ae_config=str(weights / "sqvae_geomae.yaml"),
        ae_pth=str(weights / "sqvae_geomae.safetensors"),
        sit_path_type="Linear",
        sit_prediction="velocity",
        sit_loss_weight="None",
        debug=0,
        texture_res=512,
        res=4096,
    )
    device = torch.device("cpu")
    ae, ae_config = script.load_ae(args, device)
    model = script.load_sqdiffuse(args, ae_config, device)
    count = ae.latent_vae.num_latents
    with torch.no_grad(), tempfile.TemporaryDirectory() as scratch:
        batch, queries, _, _ = script.prepare_mesh_inputs(args, str(mesh), scratch, count, device)
        condition = model.get_latent_and_condition(batch, ae, is_mode=1, is_run_sqvae=False)["condition_params"]
        points, normals = batch[f"xyz_fps_{count}"], batch[f"normal_fps_{count}"]
        noise = StackedRandomGenerator(device, torch.arange(1)).randn([1, count, model.channels], device=device)
        start = spatial_smoothing(
            torch.cat([points, 0.1 * normals], dim=-1), noise, 32, 2, smooth_iter=10, use_taubin_smoothing=True
        )
        velocity = model(start, torch.full((1,), 0.25), condition)["x"]
        fields = ae.latent_vae.decode_batch(model.denormalize_latents(start), {"xyz_query": queries[:, :25000]})
    kept = {f"field_{name}": value for name, value in fields.items()} | {
        "points": points,
        "normals": normals,
        "many_points": batch[f"xyz_fps_{4 * count}"],
        "many_normals": batch[f"normal_fps_{4 * count}"],
        "start": start,
        "velocity": velocity,
        "queries": queries[:, :25000],
    }
    np.savez(sys.argv[1], **{name: value.float().numpy() for name, value in kept.items()})


if __name__ == "__main__":
    main()
