# Stable Audio 3 small, sound effects

Stability AI's small text-to-audio model, trained for sound effects. It generates 44.1 kHz stereo audio from a text description in eight steps.
The weights are the MLX files from Stability's own optimized release, 1.6 GB: the 459-million-weight audio model at 16 bits, its decoder at 32 bits, and the T5Gemma text encoder at 16 bits.

The license is the Stability AI Community License: free for individuals, and for organizations with under one million dollars in annual revenue. The text encoder is under Gemma's terms. The manifest's license class is `gated` because of the revenue cap, although the download itself is not gated.

## Not exposed

* Lengths other than 1, 2, 5, 10 and 20 seconds. The model supports up to 120.
* Audio-to-audio generation and inpainting.
