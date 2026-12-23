# SQuadGen

Microsoft's quad layout model, MIT. From a triangle mesh it generates a quad mesh over the same surface. The weights are 3.9 GB at 32 bits.
The app runs the model's three networks through MLX, then runs the authors' C++ extraction program, from QuadTools, as a separate process to extract the quads.

The app differs from the authors' pipeline in these ways:

* The flow takes 32 second-order steps at fixed times instead of an adaptive solver's, and the fields are evaluated on a plain subdivision of the input instead of MeshLab's isotropic remesh.
* Where several fans of faces share a vertex, the app copies the vertex for each fan, so the extraction reads every face of a surface that touches itself at vertices or along edges.
* The extraction's clusters of faces are made disks no deeper than half their border's length: a cluster with a hole, a handle, no border or more depth is halved until its parts are disks. Each cluster then gives one polygon, and a border with fewer than three corners gets corners, up to four. Where two borders join the same two corners, one gets a corner in its middle: the layout would have one edge for the two.
* An edge between two corners is collapsed only if it is at most a twentieth as long as the longest edge of its polygons, and never an edge of a triangle.
* The polygons are divided on the surface. Each cluster is laid flat on its polygon, by Tutte's mapping with weights that even out the stretch, and the new vertices are read from the flat cluster. The authors move each new vertex to the nearest point of its cluster, which is the wrong point on a cluster that curves far from its polygon.
* Polygons that corners join are divided together. The piece with the most surface to a quad is divided next, until that would pass 20,000 quads. Undivided, a polygon of n corners is n quads, so a layout with more than 20,000 corners in its polygons has more quads than that: a mesh with thousands of holes, which each put corners on their polygons.
* The result is written only if the mesh is within 3% of its diagonal of the quads and the quads within that of the mesh, measured from points spread over each no farther apart than that distance, and the quads have at most 15% more area than the mesh. Quads folded over each other can stay within the distance, and add area.

## Limits

* The node fails when the quads are not within 3% of the mesh's diagonal of the mesh or have over 15% more area, as above. The model reads 4,096 points and not the mesh's connections, so its clusters can join parts that only lie close together, or hold a long part in one cluster that the grid of one polygon does not reach into. Another seed gives another layout.
* The node also fails when the layout of polygons is non-manifold, before or after its short edges are collapsed. The authors' program writes the layout's coarse polygons as its result then.
* A detail smaller than 3% of the diagonal can be cut off or bridged.
* Where a corner lies in the middle of a straight border, the quads at it are not convex.
* A polygon much smaller than its neighbors is divided as often as they are, so its quads are much smaller than theirs.
* Where a fan of faces winds around its vertex more than once, the extraction skips the faces that repeat an edge of an earlier face in the same direction.

## Not exposed

* Point counts other than 4,096. The authors' example uses 8,192.
