# CPU-only, headless replication image for "Bidirectional Sim-to-Real Transfer for GelSight
# Tactile Sensors With CycleGAN" (Chen et al., RA-L 2022).
#
# Two demos, both headless and self-terminating:
#   1. depth   - depth_reconstruction/calibrate_and_quantitatively_compare_depth.py: builds the two
#                RGB->gradient lookup tables (real sensor and Real2Sim images) from the bundled ball
#                calibration images, reconstructs depth (LUT + fast Poisson) for the 16 bundled test
#                contacts (triangle/prism/sphere/large_sphere at 0.25-1.0 mm) and compares the RMSE of
#                Real vs Real2Sim depth. The bundled Real2Sim images were produced by the authors'
#                trained CycleGAN generator (no weights are released; nothing is trained here).
#                The OpenCV/matplotlib GUI calls are replaced by no-ops (docker/run_depth_demo.py).
#   2. sim     - docker/sim_demo.py: the paper's Tacto-based simulator (simulation_tacto/: pybullet
#                contact + pyrender depth + DoG filtering + Phong shading) rendering a few tactile
#                images per object, headless (pybullet DIRECT, pyrender on OSMesa).
# The default command runs both (docker/run_demo.sh) and prints "[demo] RESULT: PASS|FAIL".
#
# Build (from the repository root):
#   docker build -t gelsight-sim2real:demo .
# Run (outputs are written to $DEMO_OUT, default a fresh temporary directory; mount one to keep them):
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void gelsight-sim2real:demo
#   docker run --rm -v "$PWD/out:/out" -e DEMO_OUT=/out gelsight-sim2real:demo
# Options: -e DEMO_PARTS="depth sim" | depth | sim ; -e SIM_OBJECTS="prism large_sphere ..."
#          -e SIM_IMAGES=6 (images per object; 3 force levels per pose, as in the upstream script)
FROM python:3.8-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PYOPENGL_PLATFORM=osmesa \
    MAKEFLAGS=-j3

RUN apt-get update && apt-get install -y --no-install-recommends \
        libosmesa6 libgl1 libglu1-mesa libglib2.0-0 build-essential \
    && rm -rf /var/lib/apt/lists/*

# Versions of the paper's era (2021-2022); numpy < 1.24 is needed by urdfpy (np.float).
# pyrender pins PyOpenGL 3.1.0, which lacks OSMesaCreateContextAttribs (upstream requirements.txt uses a
# git fork for that); pyglet 2.x breaks pyrender's import without X11. PyOpenGL 3.1.7 from PyPI includes it, so it replaces 3.1.0 afterwards.
RUN pip install \
        numpy==1.23.5 scipy==1.10.1 matplotlib==3.7.5 opencv-python-headless==4.7.0.72 \
        pybullet==3.2.5 pybulletX==0.4.1 omegaconf==2.1.2 hydra-core==1.1.2 \
        urdfpy==0.0.22 networkx==2.2 trimesh==3.9.36 pyrender==0.1.45 pyglet==1.5.27 \
    && pip install --no-deps PyOpenGL==3.1.7

WORKDIR /gelsight
COPY . /gelsight
RUN chmod +x docker/run_demo.sh \
    && useradd -m -u 1000 demo
USER demo

CMD ["/gelsight/docker/run_demo.sh"]
