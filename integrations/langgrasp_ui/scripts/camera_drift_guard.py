#!/usr/bin/env python3
"""Camera drift guard for the LangGrasp eye-to-hand setup.

The hand-eye calibration (~/.ros/so_arm_handeye.json) is only valid while the
D455 stays exactly where it was. This compares a new RGB capture with a
reference image saved right after calibrating, using the static scene, and
reports how far the camera has moved in pixels.

  save reference (run right after a successful hand-eye calibration):
      python3 camera_drift_guard.py ref  [IMAGE]
  check a capture:
      python3 camera_drift_guard.py check [IMAGE] [--max-px 3]

IMAGE defaults to ~/langgrasp_ui/work/scene/rgb.png (the latest UI capture).
The reference is stored as ~/.ros/so_arm_cam_ref.png.
Exit code for check: 0 = OK, 1 = camera moved (re-calibrate), 2 = could not tell.

How: ORB features over the whole frame, robust (RANSAC) similarity fit.
Features on the arm or on objects that moved are rejected as outliers, so
the fit follows the static scene (table, base, plate, cables...).
Needs only numpy + OpenCV (already installed).
"""
import os, sys, json, shutil
import numpy as np, cv2

DEFAULT_IMG = os.path.expanduser("~/langgrasp_ui/work/scene/rgb.png")
REF = os.path.expanduser("~/.ros/so_arm_cam_ref.png")


def measure(ref_path, img_path):
    a = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        raise SystemExit(f"cannot read {ref_path if a is None else img_path}")
    if a.shape != b.shape:
        return None, f"image sizes differ {a.shape} vs {b.shape}"
    orb = cv2.ORB_create(5000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return None, "no features"
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return None, f"only {len(m)} feature matches"
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    H, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=1.5,
                                         maxIters=5000, confidence=0.999)
    if H is None or inl.sum() < 25:
        return None, "no consistent static scene found"
    inl = inl.ravel() == 1
    # worst displacement of the fit over the image corners = what matters
    h, w = a.shape
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]])
    moved = corners @ H[:, :2].T + H[:, 2] - corners
    res = {
        "max_shift_px": float(np.linalg.norm(moved, axis=1).max()),
        "centre_shift_px": [round(float(v), 2) for v in moved[-1]],
        "rotation_deg": float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))),
        "scale": float(np.hypot(H[0, 0], H[1, 0])),
        "inliers": int(inl.sum()), "matches": len(m),
    }
    return res, None


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ("ref", "check"):
        print(__doc__); return 2
    max_px = 3.0
    if "--max-px" in args:
        i = args.index("--max-px"); max_px = float(args[i + 1]); del args[i:i + 2]
    img = args[1] if len(args) > 1 else DEFAULT_IMG
    if args[0] == "ref":
        os.makedirs(os.path.dirname(REF), exist_ok=True)
        shutil.copyfile(img, REF)
        print(f"reference saved: {REF}  (from {img})"); return 0
    if not os.path.exists(REF):
        print(f"no reference at {REF}: run 'ref' right after calibrating"); return 2
    res, err = measure(REF, img)
    if err:
        print(f"UNKNOWN: {err}"); return 2
    ok = res["max_shift_px"] <= max_px
    print(json.dumps(res, indent=1))
    print(("OK" if ok else "CAMERA MOVED") +
          f": scene shifted up to {res['max_shift_px']:.1f} px (limit {max_px:g}), "
          f"rotation {res['rotation_deg']:+.2f} deg"
          + ("" if ok else " -> hand-eye calibration is no longer valid; re-calibrate"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
