# PartField

NVIDIA's PartField (2025). It computes a feature at each point on a mesh's surface, similar within a part. Clustering the per-face features divides the mesh into parts.
The checkpoint is the one trained on Objaverse, 1.2 GB. It is under the NVIDIA License: non-commercial research and educational use only.

The model does not predict the number of parts. As in the authors' code, faces are merged into progressively larger groups, and any part count is a cut of that merge order.
