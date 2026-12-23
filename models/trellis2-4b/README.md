# TRELLIS.2 4B

Microsoft's TRELLIS.2 (December 2025), MIT. From one image of an object it generates a mesh with base color, roughness and metallic textures. It can also texture an existing mesh from an image of the object.
It runs through `lyonsno/trellis2mlx`, an MIT-licensed MLX port. The weights total 10 GB: the flow models at 512, the decoders and the shape encoder.

The image encoder is Meta's DINOv3 ViT-L/16, under the DINOv3 License, which allows use and redistribution under its own terms, and prohibits military and weapons uses. Its weights are pinned from a copy of Meta's files that is not gated; Meta's own repository is.
