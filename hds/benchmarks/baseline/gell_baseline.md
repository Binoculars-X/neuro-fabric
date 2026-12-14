GPU NVIDIA GeForce RTX 4090, PyTorch 2.14.1+cu126, CUDA 12.6, 2026-12-14T00:51:24Z

Diffusion step (100^3 voxels; one uptake application + three sweeps), microseconds per step
  Gell as shipped              float32:   196.0 (a synchronisation after every kernel)     109.6 (same kernels back to back)
  Gell, HDS border semantics   float32:   242.3 (a synchronisation after every kernel)      62.4 (same kernels back to back)
  hdsgpu fp32                  solver    49.4 + uptake pass   7.1 =    56.6   (3.46x faster than Gell as shipped)
  hdsgpu fp64                  solver   111.9 + uptake pass   7.5 =   119.5   (1.64x faster than Gell as shipped)

Full simulation, seconds per simulated minute (best = fastest window)
  Gell as shipped              median 0.03611, best 0.02375  (30 iterations)
  Gell, HDS border semantics   median 0.01740, best 0.01616  (30 iterations)
  hdsgpu fp32                  median 0.01252, best 0.01043  (30 windows)   2.88x (median), 2.28x (best) faster than Gell as shipped
  hdsgpu fp64                  median 0.02117, best 0.01654  (30 windows)   1.71x (median), 1.44x (best) faster than Gell as shipped
