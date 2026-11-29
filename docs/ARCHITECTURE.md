# Architecture

High-level overview of how the pieces fit together.

## Simulation (C + OpenGL 4.3)

The core is a Lattice Boltzmann Method (LBM) solver running entirely
on the GPU via OpenGL compute shaders.

### Simulation source map

The [CMake targets](../simulation/CMakeLists.txt) group the files in [`simulation/src/`](../simulation/src/) as follows.

| CMake target | Source | Purpose |
| --- | --- | --- |
| `lattice_mesh` | [`voxelize.c`](../simulation/src/voxelize.c) | Rasterizes triangle meshes into the simulation grid. |
| `lattice_io` | [`checkpoint.c`](../simulation/src/checkpoint.c) | Reads and writes the binary checkpoint format. |
| `lattice_io` | [`surface.c`](../simulation/src/surface.c) | Accumulates surface force and density samples and maps results onto the mesh. |
| `lattice_util` | [`cli.c`](../simulation/src/cli.c) | Parses and validates command-line options. |
| `lattice_util` | [`convergence.c`](../simulation/src/convergence.c) | Tracks convergence and early-stop criteria. |
| `lattice_util` | [`drag_metrics.c`](../simulation/src/drag_metrics.c) | Estimates vortex-shedding frequency and Strouhal number from lift samples. |
| `lattice_util` | [`manifest.c`](../simulation/src/manifest.c) | Writes run metadata and results as JSON. |
| `lattice_util` | [`ml_predict.c`](../simulation/src/ml_predict.c) | Loads the trained surrogate and predicts drag and lift coefficients. |
| `lattice_gl` | [`gl_context.c`](../simulation/src/gl_context.c) | Sets up the OpenGL context for interactive or headless runs. |
| `lattice_gl` | [`gl_helpers.c`](../simulation/src/gl_helpers.c) | Provides GL diagnostics and PPM frame capture. |
| `lattice_gl` | [`lbm.c`](../simulation/src/lbm.c) | Manages the GPU lattice and dispatches the LBM solver steps. |
| `lattice_gl` | [`lbm_surface.c`](../simulation/src/lbm_surface.c) | Extracts surface cells and samples the solver data used for surface results. |
| `lattice_gl` | [`model_bounds.c`](../simulation/src/model_bounds.c) | Computes transformed model bounds and builds triangle collision data. |
| `lattice_gl` | [`opengl_utils.c`](../simulation/src/opengl_utils.c) | Compiles and links graphics and compute shaders. |
| `lattice_gl` | [`superres.c`](../simulation/src/superres.c) | Upscales the velocity field on the GPU. |
| `lattice_gl` | [`view_matrix.c`](../simulation/src/view_matrix.c) | Builds the orbit camera view matrix. |
| `lattice_gl` | [`vti_export.c`](../simulation/src/vti_export.c) | Accumulates flow statistics and exports VTK image data. |
| `3d_fluid_simulation_car` | [`main.c`](../simulation/src/main.c) | Runs the application setup and simulation loop. |
| `3d_fluid_simulation_car` | [`event_handlers.c`](../simulation/src/event_handlers.c) | Handles SDL input for the camera, visualization, and run controls. |
| `3d_fluid_simulation_car` | [`render_model.c`](../simulation/src/render_model.c) | Draws the model wireframe. |
| `voxelize_obj` | [`voxelize_main.c`](../simulation/src/voxelize_main.c) | Runs the standalone OBJ-to-VOXB converter. |

### Compute shaders (simulation/shaders/)

| Shader              | Purpose                                      |
|---------------------|----------------------------------------------|
| lbm_collide.comp    | D3Q19 collision (BGK, regularized, MRT, or entropic), BCs, inlet turbulence |
| lbm_stream.comp     | Streaming step (pull from neighbors)         |
| lbm_force.comp      | Momentum exchange for drag/lift forces       |
| particle_lbm.comp   | Particle advection using LBM velocity field  |
| particle.comp       | Legacy particle update                       |

### Data flow per frame

```
for each substep (10x per frame):
    lbm_collide.comp   f -> f_new   (boundary conditions + collision)
    lbm_stream.comp    f_new -> f   (propagate distributions)
    lbm_force.comp     accumulate boundary force (when averaging is on)

f and f_new hold f_i - w_i, not f_i (Lehmann et al. 2022). Values near
zero keep more float32 bits. Anything that reads or writes them must add
or subtract the D3Q19 weights.

particle_lbm.comp      sample velocity field, move particles
force readback         window-averaged drag/lift every 20 frames
render particles       draw as GL_POINTS with color modes
```

### Solid voxelization

OBJ meshes are loaded via `obj-file-loader/`, transformed (scale,
center, rotate), then rasterized to the LBM grid using ray casting
in `LBM_SetSolidMesh()`. Each grid cell is marked solid or fluid.

### Drag coefficient

Computed via momentum exchange (Mei-Luo-Shyy method) in the force
shader. For each fluid cell adjacent to a solid cell, the momentum
transferred through bounce-back is summed per workgroup in float.
The CPU adds the partial sums in double and normalizes by dynamic
pressure and the frontal area of the mesh.

## Python tools and tests

- [`ml/cli.py`](../ml/cli.py) is the entry point for the Python tools. Mesh preparation uses [`mesh_convert.py`](../ml/mesh_convert.py), [`preprocess.py`](../ml/preprocess.py), and [`voxelize.py`](../ml/voxelize.py).
- [`ml/data_gen.py`](../ml/data_gen.py) collects training data from solver runs; [`ml/study.py`](../ml/study.py) runs parameter studies and gathers manifests for analysis with tools such as [`ml/gci.py`](../ml/gci.py). Shape optimization and super-resolution tools live in [`ml/shapeopt/`](../ml/shapeopt/) and [`ml/superres/`](../ml/superres/).
- [`simulation/test/`](../simulation/test/) holds the C unit tests and the shell integration test registered with CTest. [`tests/`](../tests/) holds pytest coverage for the Python tooling, including mesh handling, studies, and ML helpers.

## Website (Next.js + React)

```
website/src/
  app/
    page.tsx              Main page, state management, render trigger
    api/render/route.ts   Backend route, rate limiting, Modal proxy
    docs/page.tsx         White paper / documentation
  components/
    ControlPanel.tsx      Parameter sliders and model selection
    StatusDisplay.tsx      Job progress bar
    VideoPlayer.tsx        S3 video playback
    ResultsPanel.tsx       Cd/Cl display, CSV export, run history
```

### Render flow

1. User sets params in ControlPanel, clicks Render
2. `page.tsx` POSTs to `/api/render`
3. Route handler forwards to Modal endpoint
4. Modal runs the simulation, encodes video, uploads to S3
5. Response comes back with video URL + Cd/Cl values
6. VideoPlayer shows the video, ResultsPanel shows coefficients

## Infrastructure

### Modal (GPU compute)

`simulation/modal_worker.py` defines the Modal app:

- **build_simulation()** -- clones repo, runs cmake + make
- **render_simulation()** -- starts Xvfb, runs the binary headless,
  encodes frames to MP4 with ffmpeg, uploads to S3
- **render_endpoint()** -- HTTP POST wrapper for render_simulation

Uses a T4 GPU, Debian Slim image with OpenGL (software Mesa),
and a persistent build cache volume.

### Vercel

Hosts the Next.js frontend. Deploys automatically from master.
The `MODAL_RENDER_ENDPOINT` env var connects it to Modal.

### S3

Rendered videos are stored in the `fluid-sim-renders` bucket
(eu-west-2). URLs follow the pattern:
`https://fluid-sim-renders.s3.eu-west-2.amazonaws.com/renders/{job_id}.mp4`
