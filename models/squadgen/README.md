# SQuadGen

Microsoft's quad layout model, MIT. From a triangle mesh it generates a quad mesh over the same surface. The weights are 3.9 GB at 32 bits.
The app runs the model's three networks through MLX, then runs the authors' C++ extraction program, from QuadTools, as a separate process to extract the quads.

The app differs from the authors' pipeline in two ways: the flow takes 32 second-order steps at fixed times instead of an adaptive solver's, and the fields are evaluated on a plain subdivision of the input instead of MeshLab's isotropic remesh.

## Limits

* On a non-manifold surface the extraction skips some faces: those with an edge that an earlier face already has in the same direction.
* The quads are not projected back onto the input surface, beyond what the extraction does.
* When the first patch layout is non-manifold, mostly on meshes with borders or thin parts, the extraction repairs it. If a layout stays non-manifold the node fails, where the authors' program writes the layout's coarse polygons as its result. Another seed gives another layout.

## Not exposed

* Point counts other than 4,096. The authors' example uses 8,192.
