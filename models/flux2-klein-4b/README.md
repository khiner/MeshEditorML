# FLUX.2 klein 4B

Black Forest Labs' distilled text-to-image model, Apache 2.0. It generates an image in four steps without guidance.
The weights are 16 GB at 16-bit: a 4-billion-weight transformer, a Qwen3 4B text encoder and an autoencoder.
It runs in MLX through [`mflux`](https://github.com/filipstrand/mflux) (MIT), which reads the pinned weights in the format Black Forest Labs publishes.
`native.py` runs the transformer and the autoencoder from mflux's weights in fewer passes over memory, the autoencoder in float16 and in strips of rows.

## Not exposed

* Image sizes other than 1024 by 1024.
* Edits from more than one input image.
