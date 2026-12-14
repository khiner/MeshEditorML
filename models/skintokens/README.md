# SkinTokens

VAST's rigging model (TokenRig), MIT. From a mesh it generates a skeleton and per-vertex bone weights. Given an existing skeleton, it generates only the weights.
It runs through LocalAI's C++ port, `skin-tokens.cpp` (Apache-2.0). The weights are the port's 16-bit GGUF conversion, 1.2 GB.

## Limits

* Skin weights are used as the model outputs them. The port's option to clean them up by distance along the surface is off.
