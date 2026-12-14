# Kimodo, SOMA RP

NVIDIA's text-to-motion model, under the NVIDIA Open Model License. From a text description it generates a human motion at 30 frames per second: the rotations of a 30-joint skeleton and the path of its root.
It runs through LocalAI's C++ port, `kimodo.cpp` (Apache-2.0).

The text encoder is LLM2Vec on Llama 3 8B, which is under Meta's Llama 3 license.
The weights are the port's GGUF conversions: the motion model at 32 bits (1.1 GB) and the text encoder at about 4.5 bits (5.1 GB).

## Not exposed

* Motions longer than 10 seconds, and sequences of several descriptions.
* Constraints: keyframes, paths and end-effector targets.
