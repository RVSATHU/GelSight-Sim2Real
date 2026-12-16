"""Headless runner for depth_reconstruction/calibrate_and_quantitatively_compare_depth.py.

Copies depth_reconstruction/ into an output directory (so tracked files such as calib_res.txt are not
rewritten), replaces the OpenCV/matplotlib GUI calls by no-ops (the bundled calib_res.txt already holds
the ball centres/radii, so pressing Esc in the trimming window is equivalent to accepting them) and runs
the upstream script unchanged. Prints one line per test contact with the RMSE of the depth maps
reconstructed from the Real and Real2Sim images, and a summary.
Usage: python3 run_depth_demo.py <repo_root> <output_dir>
"""
import math
import os
import runpy
import shutil
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    repo_root, out_dir = sys.argv[1], sys.argv[2]
    src = os.path.join(repo_root, "depth_reconstruction")
    work = os.path.join(out_dir, "depth_reconstruction")
    if os.path.isdir(work):
        shutil.rmtree(work)
    shutil.copytree(src, work)

    # Headless: no windows; waitKey returns Esc so the trimming loop accepts the stored circle.
    cv2.namedWindow = lambda *a, **k: None
    cv2.resizeWindow = lambda *a, **k: None
    cv2.imshow = lambda *a, **k: None
    cv2.destroyAllWindows = lambda *a, **k: None
    cv2.waitKey = lambda *a, **k: 27

    labels = []
    rows = []
    orig_xlabel = plt.xlabel
    orig_suptitle = plt.suptitle

    def xlabel(text, *a, **k):
        labels.append(text)
        return orig_xlabel(text, *a, **k)

    def suptitle(text, *a, **k):
        rmse = [float(t.split(":")[1].split()[0]) for t in labels[-2:]]
        rows.append((text, rmse[0], rmse[1]))
        print("[depth] {} | RMSE real {:.4f} mm | RMSE real2sim {:.4f} mm".format(text, rmse[0], rmse[1]),
              flush=True)
        return orig_suptitle(text, *a, **k)

    plt.xlabel = xlabel
    plt.suptitle = suptitle
    plt.show = lambda *a, **k: plt.close("all")

    os.chdir(work)
    sys.path.insert(0, work)
    runpy.run_path(os.path.join(work, "calibrate_and_quantitatively_compare_depth.py"), run_name="__main__")

    n = len(rows)
    ok = n == 16 and all(math.isfinite(r[1]) and math.isfinite(r[2]) for r in rows)
    mean_real = sum(r[1] for r in rows) / max(n, 1)
    mean_gan = sum(r[2] for r in rows) / max(n, 1)
    better = sum(1 for r in rows if r[2] < r[1])
    print("[depth] contacts={} mean RMSE real={:.4f} mm real2sim={:.4f} mm; real2sim better in {}/{}".format(
        n, mean_real, mean_gan, better, n))
    print("[depth] figures in {}".format(os.path.join(work, "result")))
    ok = ok and mean_gan < mean_real
    print("[depth] RESULT: {}".format("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
