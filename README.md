# CUMVS(APD)

APD-MVS depth estimation inside the CUMVS production pipeline.

---

## Description

This repository integrates the algorithm of [APD-MVS](https://github.com/whoiszzj/APD-MVS)
(Wang et al., CVPR 2023; reference implementation by Zhaojie Zeng) into
[cuda-multi-view-stereo](https://github.com/fixstars/cuda-multi-view-stereo) (CUMVS, Fixstars),
a C++/CUDA Multi-View Stereo library. APD-MVS runs as an additional PatchMatch backend next to
CUMVS's Gipuma- and ACMH-style backends, and it is selected with `--apd`.

The result reconstructs as well as APD-MVS in half the time. The algorithm is APD-MVS's; the
input handling, view selection and fusion frontend are CUMVS's; the integration and the
performance work on the APD-MVS kernels and host code are done in this repository.

<div align="center">
<img src="docs/images/runtime-apd.png" width=1024>
</div>

---

## Performance

All 13 scenes of the ETH3D High-res multi-view training dataset at native resolution, mean of
five repeats per scene. Runtime excludes the input converter.

| | APD-MVS | CUMVS(APD) |
|---|---:|---:|
| Total runtime (13 scenes) | 83,761 s | **41,917 s** (2.00×) |
| Speedup per scene | | 1.94× (terrains) to 2.08× (relief_2) |
| Mean F1-score at 2 cm | 0.866 | 0.867 |
| Peak device memory | 8.3 GiB | 11.1 GiB |
| Peak host memory | 41 GiB | 65 GiB |

CUMVS(APD) keeps the maps of every image in host memory and keeps device copies of the
views between passes, trading memory for fewer transfers. With images capped at 3200 px
(`--max-image-size=3200`) the 13 scenes take 9,756 s at a mean F1-score of 0.848, with a peak
of 4.0 GiB device memory.

### Settings

|Key|Value|
|---|---|
|CPU|AMD Ryzen 9 9950X3D|
|GPU|NVIDIA GeForce RTX 5070 (12 GiB), SM clock locked at 2310 MHz|
|Build|this repository's `Dockerfile` (CUDA 12.8.1, `sm_120`)|

The figures are drawn by `docs/plot_runtime.py` (`uv run docs/plot_runtime.py`).

---

## Changes against APD-MVS

**Integration.** View selection, image loading and fusion are CUMVS's. The depth range
follows APD-MVS (SfM points inside the camera frustum) rather than CUMVS (all SfM points). The APD-MVS kernels are built with `--use_fast_math --maxrregcount=128`, as
upstream. Intermediate depth, normal and reliability maps stay in memory instead of on disk.

**Fixes.** `RescaleMatToTargetSize` zero-initializes its output and no longer swaps the row and
column scales, which left part of the upscaled maps uninitialized. `DepthToWeak` labels a pixel
unreliable when all of its selected views have zero weight, instead of dividing by zero.

**Performance**, by stage. With a fixed seed most changes leave the point cloud identical; the
8-bit textures change it without a measurable effect on the F1-score.

- *Input loading:* images are converted once per run and resized once per scale; host buffers
  are reused; images and depth maps stay on the device across passes; pinned, parallel readback.
- *Anchor search:* `FindNearestStrongPoint` as a column pass and a row pass; `GenNeighbours`
  skips repeated probes, keeps its random state and its best anchors in registers;
  `InitRandomStates` applies tabulated skip-ahead matrices.
- *Propagation:* unrolled matching-cost windows; no cost evaluation for views of zero weight;
  cameras in constant memory; 8-bit image textures.
- *Reliability classification:* the cost sweep of `DepthToWeak` also serves `LocalRefine`.

`APD_SEED=<n>` fixes the random seed for repeatable runs.

---

## Based on CUMVS

CUMVS simplifies recent PatchMatch algorithms such as [ACMM](https://github.com/GhiXu/ACMM) and
optimizes them for GPU and CPU: shared memory and texture fetches in the propagation kernels,
multi-core host processing and little disk access. Its own backends remain available. Figures
from the original CUMVS README:

<div align="center">
<img src="docs/images/runtime-cumvs.png" width=1024>
</div>

| method | Mean F1 at 2 cm (ETH3D training, 3200 px) | Runtime (13 scenes) |
|--------|---:|---:|
| ACMM   | 78.9 | 12,278 s |
| CUMVS  | 81.8 | 2,140 s |

---

## Requirements

|Package Name|Minimum Requirements|Note|
|---|---|---|
|CMake|version >= 3.18||
|CUDA Toolkit|compute capability >= 6.0||
|OpenCV|version >= 4.6.0|with the CUDA and Viz modules from [opencv_contrib](https://github.com/opencv/opencv_contrib)|
|VTK|version >= 9.0|needed for OpenCV Viz module|
|Eigen|version >= 3.4||

The `Dockerfile` pins all of them.

---

## How to build

```bash
docker build -t cumvs-apd .                                   # sm_120 (RTX 50 series)
docker build --build-arg CUDA_ARCH=86 -t cumvs-apd:sm86 .     # other GPUs
```

or natively:

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
```

## How to run

Prepare the input of an ETH3D scene, then reconstruct it with APD-MVS:

```bash
build/samples/app_initialize_ETH3D /path_to_eth3d/pipes_dslr_undistorted/pipes --output-directory=inputs/pipes
build/samples/app_patch_match_mvs inputs/pipes --apd --max-image-size=8192   # native resolution
```

The point cloud is written to `output/point_cloud_dense.ply`. APD-MVS's schedule is fixed, so
`--method`, `--pm-iterations`, `--gc-iterations` and `--multi-scale` are rejected together with
`--apd`. Without `--apd` the program behaves as the original CUMVS. Use `--help` for all options.

---

## Credits and license

- CUMVS: the "adaskit Team", [Fixstars Corporation](https://www.fixstars.com/). Apache License 2.0.
- APD-MVS: Zhaojie Zeng. MIT License, see `modules/cuda_multi_view_stereo/src/apd/LICENSE`.
- Integration and optimization of APD-MVS in CUMVS: part of an MSc thesis at Eötvös Loránd University, Faculty of Informatics, and Aalto University, School of Electrical Engineering (2026).

## License

Apache License 2.0 (see `LICENSE` and `NOTICE`). The code derived from CUMVS
(Fixstars Corporation) is Apache-2.0. The APD-MVS code under
`modules/cuda_multi_view_stereo/src/apd/` keeps its MIT license
(`modules/cuda_multi_view_stereo/src/apd/LICENSE`).
