"""Headless version of simulation_tacto/generate_simulation_images.py.

Same procedure as the upstream script (random planar offset / roll / pitch / yaw, move the object down
in 0.1 mm steps until Tacto reports contact, push 5 mm further and render at 3 force levels between 15 and
20 N), but with pybullet in DIRECT mode, the simulation stepped in the main thread instead of
pybulletX's real-time SimulationThread, the Tacto GUI disabled and pyrender on OSMesa. Only a few objects
and images are rendered (SIM_OBJECTS, SIM_IMAGES).
Usage: python3 sim_demo.py <repo_root> <output_dir>
"""
import math
import os
import sys

import cv2
import numpy as np
import pybullet as p

MAX_OFFSET_PLANAR = 0.0055
MAX_OFFSET_ROLL = 0.1
MAX_OFFSET_PITCH = 0.1
MAX_OFFSET_YAW = 3.1
NUM_FORCE = 3
MIN_FORCE = 15
MAX_FORCE = 20
SMALL_ROLL_PITCH = {'moon': False, 'cylinder': False, 'random': False, 'parallel_lines': True,
                    'line': True, 'triangle': False, 'dots': True, 'cylinder_shell': False,
                    'large_sphere': True, 'cylinder_side': True, 'hexagon': False, 'wave': True,
                    'torus': True, 'prism': False, 'small_sphere': True, 'cone': True, 'pacman': False,
                    'dot_in': True}


def step(seconds):
    for _ in range(max(1, int(round(seconds * 240)))):
        p.stepSimulation()


def run_object(name, n_images, sim_dir, out_dir, rng):
    import pybulletX as px
    import tacto

    sensor = tacto.Sensor(width=320, height=320, visualize_gui=False,
                          config_path=os.path.join(sim_dir, "conf", "config_thusight.yml"))
    client = px.init(mode=p.DIRECT)
    p.setGravity(0, 0, 0)
    body = px.Body(urdf_path="objects/THUsight.urdf", base_position=[0, 0, 0],
                   base_orientation=[0.0, -0.707106, 0.0, 0.707106], use_fixed_base=True)
    sensor.add_camera(body.id, [-1])
    obj = px.Body(urdf_path="objects/{}.urdf".format(name), base_position=[0, 0, 0.1], global_scaling=1)
    sensor.add_body(obj)
    cid = p.createConstraint(obj.id, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0.1])

    scale = 0.5 if SMALL_ROLL_PITCH[name] else 1.0
    static = sensor.static[0][0].astype(np.float32)
    obj_dir = os.path.join(out_dir, "rgb", name)
    os.makedirs(obj_dir, exist_ok=True)
    stats = []
    index = 0
    for _ in range(math.ceil(n_images / NUM_FORCE)):
        pos = rng.random(3) * 2 * MAX_OFFSET_PLANAR - MAX_OFFSET_PLANAR
        pos[2] = 0
        pos += (0, 0, 0.07)
        roll = (rng.random() * 2 - 1) * MAX_OFFSET_ROLL * scale
        pitch = (rng.random() * 2 - 1) * MAX_OFFSET_PITCH * scale
        yaw = (rng.random() * 2 - 1) * MAX_OFFSET_YAW
        ori = p.getQuaternionFromEuler([roll, pitch, yaw])
        p.changeConstraint(cid, pos, ori, maxForce=1)
        step(1.0)
        _, _, contact = sensor.render()
        steps = 0
        while not contact and steps < 1000:
            pos = (pos[0], pos[1], pos[2] - 0.0001)
            p.changeConstraint(cid, pos, ori, maxForce=0.1)
            step(0.01)
            _, _, contact = sensor.render()
            steps += 1
        pos = (pos[0], pos[1], pos[2] - 0.005)
        for force in np.linspace(MIN_FORCE, MAX_FORCE, NUM_FORCE):
            p.changeConstraint(cid, pos, ori, maxForce=force)
            step(0.01)
            color, depth, contact = sensor.render()
            if contact:
                index += 1
                cv2.imwrite(os.path.join(obj_dir, "{}.png".format(index)), color[0])
                diff = float(np.mean(np.abs(color[0].astype(np.float32) - static)))
                stats.append((diff, float(np.max(depth[0]))))
                print("[sim] {} #{}: contact at z={:.4f} m, force {:.1f} N, max depth {:.3f} mm, "
                      "mean |img - no-contact| {:.2f}".format(name, index, pos[2], force,
                                                            stats[-1][1] * 1000, diff), flush=True)
    p.disconnect(client)
    return stats


def main():
    repo_root, out_dir = sys.argv[1], os.path.join(sys.argv[2], "simulation")
    sim_dir = os.path.join(repo_root, "simulation_tacto")
    objects = os.environ.get("SIM_OBJECTS", "prism large_sphere triangle cylinder torus").split()
    n_images = int(os.environ.get("SIM_IMAGES", "6"))
    os.chdir(sim_dir)
    sys.path.insert(0, sim_dir)
    rng = np.random.default_rng(int(os.environ.get("SIM_SEED", "0")))
    ok = True
    for name in objects:
        stats = run_object(name, n_images, sim_dir, out_dir, rng)
        good = [s for s in stats if s[0] > 1.0 and s[1] > 0]
        print("[sim] {}: {} images with contact, {} with a visible imprint".format(name, len(stats), len(good)))
        ok = ok and len(good) >= n_images // 2
    print("[sim] images in {}".format(os.path.join(out_dir, "rgb")))
    print("[sim] RESULT: {}".format("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
