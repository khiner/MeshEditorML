# SAM 3

Meta's SAM 3 (2025). Given an image and a short text prompt, it segments everything in the image that matches the prompt.
It runs through mlx-vlm's port. The weights are mlx-community's 16-bit conversion (1.7 GB), which is not gated; Meta's own repository is.
The license is Meta's SAM License: use and redistribution under its terms, which prohibit military and some other uses.

## Not exposed

* Separate detections. The function returns one combined mask; the model also outputs a box and a score for each detection.
* Box and point prompts.
* Video.
