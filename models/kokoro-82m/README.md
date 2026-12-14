# Kokoro-82M

hexgrad's 82-million-weight text-to-speech model, Apache 2.0. Its input is phonemes from `espeak-ng` (GPL-3.0-or-later, like MeshEditor).
The exported functions are traced from [`kokoro-mlx`](https://github.com/gabrimatic/kokoro-mlx) (MIT), loaded with mlx-community's 16-bit safetensors.
Four of the 54 voices are pinned: `af_heart`, `am_michael`, `bf_emma` and `bm_george`.

## Not exposed

* The other 50 voices, and languages other than English.
