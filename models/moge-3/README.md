# MoGe-3

Microsoft's single-image geometry model, MIT. From one image it estimates 3D points, a mask, a metric scale and a surface normal at each texel.
The pinned checkpoint is the one with the large DINOv2 encoder, 331 million weights.

## Not exposed

* The refiner, an extra 39 million weights that corrects each point's depth.
* Finer grids. The function is traced for about 1,800 tokens; the model supports up to 3,600.
