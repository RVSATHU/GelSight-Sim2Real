---
venue: RAL
year: 2022
repo: RVSATHU__GelSight-Sim2Real
url: https://github.com/RVSATHU/GelSight-Sim2Real
commit: 5f7be9c
paper: Bidirectional Sim-to-Real Transfer for GelSight Tactile Sensors With CycleGAN
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/run_depth_demo.py, docker/sim_demo.py
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: bundled (depth_reconstruction/quantitative_real_gan real + Real2Sim images, 12 MB)
demo: Real vs Real2Sim depth reconstruction (LUT calibration + Poisson, RMSE on 16 contacts) and headless Tacto simulation of tactile images for 5 objects
run_command: docker build -t osrr/rvsathu__gelsight-sim2real:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/rvsathu__gelsight-sim2real:demo
result: partial
result_detail: "Depth: 16 contacts, mean RMSE Real 0.077 mm vs Real2Sim 0.047 mm, Real2Sim better in 12/16, avg improvement 33.1% (upstream script); sim: 30/30 Tacto images with imprint (prism, large_sphere, triangle, cylinder, torus); [demo] RESULT: PASS"
fixes: headless cv2/matplotlib stubs (waitKey returns Esc, stored calib_res.txt used); work on a copy so tracked calib_res.txt is not rewritten; bullseye-security apt 404 -> bookworm base; PyOpenGL 3.1.7 --no-deps over pyrender's 3.1.0 pin (instead of git fork); pyglet 1.5.27 and libglu1-mesa for pyrender import; numpy 1.23.5 / networkx 2.2 for urdfpy; simulator main loop rewritten for pybullet DIRECT without SimulationThread/GUI
image_size: 1.39 GB
build_minutes: 2
work_minutes: 45
date: "2026-12-16"
---

## Summary

The repository holds the non-GAN parts of the paper: a Tacto-based GelSight ("THUsight") simulator, dataset
split scripts and the Real2Sim depth-reconstruction evaluation. The CycleGAN itself is the unmodified
upstream project and no trained generator is released, but the Real2Sim images used in the evaluation are
bundled. Both runnable parts were containerized CPU-only and headless: the upstream depth evaluation script
runs unchanged (GUI stubbed) and reports that depth from Real2Sim images is more accurate (mean RMSE
0.047 mm vs 0.077 mm, average per-contact improvement 33.1%), which is the paper's Real2Sim claim; the
simulator renders tactile images with imprints for 5 object classes. No training was run.

## Repository

- `simulation_tacto/`: modified Tacto (pyrender depth, DoG filter, Phong shading), sensor/object URDFs,
  `generate_simulation_images.py` (pybullet GUI, Hydra).
- `depth_reconstruction/`: `calibrate_and_quantitatively_compare_depth.py` (GelSlim-3.0-style ball
  calibration -> RGB/gradient LUT, fast Poisson integration, RMSE vs analytic GT for triangle, prism,
  sphere, large_sphere at 0.25-1.0 mm) with bundled real and Real2Sim images.
- `data_processing_scripts/`: train/val/test split helpers for CycleGAN data.
- Automatic triage: Python only, no DL framework, no Dockerfile.

## Steps

1. Read README and code. The depth script opens OpenCV windows (`cv2.namedWindow`, `imshow`, `waitKey`
   loop for manual circle trimming with `direct_pass=False`) and `plt.show()` per figure; it also rewrites
   the tracked `real|sim/calib_res.txt`. The simulator uses `p.GUI`, a pybulletX real-time
   `SimulationThread` and the Tacto GUI.
2. Wrote `Dockerfile` (python:3.8, era pins) and `docker/` scripts. All runs with `--cpus=3`,
   `-e NVIDIA_VISIBLE_DEVICES=void`, `MAKEFLAGS=-j3` (nothing is compiled).
3. Build 1 on `python:3.8-slim-bullseye`: `libosmesa6_20.3.5-1+deb11u1 ... 404 Not Found` from
   debian-security -> switched to `python:3.8-slim-bookworm`.
4. Build 2: `pyrender 0.1.45 depends on PyOpenGL==3.1.0` (ResolutionImpossible with 3.1.7). Upstream
   requirements use a PyOpenGL git fork for OSMesa; installed PyOpenGL 3.1.7 from PyPI afterwards with
   `--no-deps` (it has `OSMesaCreateContextAttribs`).
5. Run 1 (sim): `AttributeError: 'NoneType' object has no attribute 'XRenderFindVisualFormat'` (pyglet 2.x
   imported by pyrender.viewer) -> pinned pyglet 1.5.27; then `ImportError: Library "GLU" not found` ->
   added `libglu1-mesa`. Then the sim demo passed.
6. `docker/run_depth_demo.py`: copies `depth_reconstruction/` to the output dir, replaces the cv2 GUI
   functions by no-ops with `waitKey` returning 27 (Esc, i.e. accept the circle loaded from the bundled
   `calib_res.txt`), `plt.show` closes figures, and captures the RMSE strings the script puts on its
   figures; then `runpy` runs the upstream script unchanged.
7. `docker/sim_demo.py`: same procedure as `generate_simulation_images.py` (random planar/roll/pitch/yaw
   offset, lower 0.1 mm until Tacto contact, push 5 mm, render at 15/17.5/20 N) with pybullet DIRECT and the
   simulation stepped in the main thread (240 steps per simulated second, matching the sleeps), Tacto GUI
   off, pyrender on OSMesa. Default 5 objects x 6 images, seed 0.
8. Full run (6 min 15 s, non-root user `demo`): PASS.

## Result

```
[INFO] Time cost : 2.88min
[depth] Object: triangle, GT Depth: 1.00 mm | RMSE real 0.0580 mm | RMSE real2sim 0.0710 mm
[depth] Object: triangle, GT Depth: 0.50 mm | RMSE real 0.0770 mm | RMSE real2sim 0.0510 mm
[depth] Object: prism, GT Depth: 0.75 mm | RMSE real 0.1110 mm | RMSE real2sim 0.0480 mm
[depth] Object: sphere, GT Depth: 0.25 mm | RMSE real 0.0450 mm | RMSE real2sim 0.0610 mm
[depth] Object: sphere, GT Depth: 1.00 mm | RMSE real 0.0880 mm | RMSE real2sim 0.0280 mm
[depth] Object: large_sphere, GT Depth: 1.00 mm | RMSE real 0.1260 mm | RMSE real2sim 0.0570 mm
...
AVG percentage improved:  33.12971055848791
[depth] contacts=16 mean RMSE real=0.0772 mm real2sim=0.0466 mm; real2sim better in 12/16
[depth] RESULT: PASS
[sim] torus #3: contact at z=0.0650 m, force 20.0 N, max depth 0.998 mm, mean |img - no-contact| 5.12
[sim] torus: 6 images with contact, 6 with a visible imprint
[sim] RESULT: PASS
[demo] RESULT: PASS
```

Real2Sim is worse for 3/16 contacts (triangle 1.0 and 0.25 mm, sphere 0.25 mm) and equal for 1 (prism 0.25 mm).
Figures (`result/<shape>_<depth>.png`: Real / Real2Sim image, both depth maps, RMSE) were inspected: depth
from Real2Sim shows less background offset than from Real. Simulated images show the expected
coloured Phong-shaded imprints (e.g. torus ring) on the THUsight background.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/RVSATHU__GelSight-Sim2Real.git
cd RVSATHU__GelSight-Sim2Real
docker build -t gelsight-sim2real:demo .
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void gelsight-sim2real:demo
# keep outputs (figures, LUTs, simulated images):
mkdir -p out && chmod 777 out
docker run --rm -v "$PWD/out:/out" -e DEMO_OUT=/out gelsight-sim2real:demo
# only one part / other objects:
docker run --rm -e DEMO_PARTS=sim -e SIM_OBJECTS="wave dots moon" -e SIM_IMAGES=3 gelsight-sim2real:demo
```

## Limitations / notes

- The CycleGAN (training and Sim2Real/Real2Sim generation) is not in the repo and no weights are released;
  it is out of scope (training). The depth evaluation uses the authors' pre-generated Real2Sim images.
- The paper's own RMSE table could not be retrieved (IEEE page not accessible to the fetcher), so the
  numbers are compared only with the paper's qualitative claim (Real2Sim gives more accurate depth); the
  upstream script's own summary metric is 33.1% average improvement.
- RMSE values come from the figure labels (3 decimals) printed by the upstream script.
- In the simulator, every object is already in contact at the start height z = 0.07 m (the upstream comment
  says it never is), so the "move down until contact" loop never runs and indentation depth (0.5/0.75/1.0 mm)
  comes from Tacto's force-based adjustment. The same would happen in the upstream GUI script.
- CPU only; no GPU needed (pyrender via OSMesa).

## Reviewer note (2026-12-16)

Downgraded success → partial. The upstream depth-comparison script ran unmodified on the authors' bundled Real and Real2Sim images: Real2Sim gives lower RMSE on 12 of 16 contacts, with a 33.1% average improvement. This matches the paper's qualitative claim, but the paper's RMSE table was not compared. The core Real2Sim GAN translation was not run either: the repo releases no generator weights, and training is out of scope, so only the authors' pre-generated images were evaluated. The Tacto simulator ran through a headless rewrite of its main loop.
