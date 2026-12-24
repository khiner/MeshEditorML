# StableMaterials

Giuseppe Vecchio's text-to-material model (2024, [arXiv 2406.09293](https://arxiv.org/abs/2406.09293)). From a text or an image prompt it generates five 512 by 512 maps of one material in four steps: base color, normal, height, roughness and metallic.
An image prompt gives a new material that resembles the image. It does not separate the image into maps.
`native.py` ports the model to MLX, with 16-bit weights.

A tiled material repeats exactly. Its maps differ slightly from the original's, which pads and crops where this export wraps around.

The only license statement is the model card's `openrail` tag, which names a family of licenses. The repository has no license file.
The family's common text, the [CreativeML Open RAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license/raw/main/license.txt), permits use and redistribution, claims no rights in the output, and prohibits a list of harmful uses that must be passed on with the model.
The manifest's license class is `gated` because of those restrictions.
The training data is [MatSynth](https://huggingface.co/datasets/gvecchio/MatSynth) and images generated with SDXL.

## Not exposed

* Several materials per run.
* The 50-step version of the model.
* The guidance scale, which changes a material no more than another seed does. The export fixes the model card's 10.
* A negative prompt, which the four-step version ignores.
* The paper's refiner for higher resolutions and its inpainting pipeline, which are not released.
