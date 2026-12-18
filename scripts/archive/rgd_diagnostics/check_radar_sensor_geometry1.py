"""
Find each radar's MOUNTING POSITION and YAW in car coordinates.   -> overwrites scripts/check_radar_sensor_geometry.py

Model:  (x_cc, y_cc) = R(yaw) @ (sensor-frame x, y) + origin,   sensor-frame from (r_sc, phi_sc).
The old version tried only "constant origin" (no rotation), which cannot work for a radar mounted at an
angle: that is why its best median error was ~4.7 m. This version fits rotation + translation (Kabsch)
for every angle unit / axis convention and reports the residual. A correct model gives a residual of a
few centimetres. Run on three files; the answers must agree.
"""
from pathlib import Path

import h5py
import numpy as np

ROOT = Path.home() / "Datasets" / "RadarGhostDataset" / "original"
CONVENTIONS = {
    "x=r cos, y= r sin": lambda r, p: np.c_[r * np.cos(p), r * np.sin(p)],
    "x=r cos, y=-r sin": lambda r, p: np.c_[r * np.cos(p), -r * np.sin(p)],
    "x=r sin, y= r cos": lambda r, p: np.c_[r * np.sin(p), r * np.cos(p)],
    "x=r sin, y=-r cos": lambda r, p: np.c_[r * np.sin(p), -r * np.cos(p)],
}


def kabsch(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    R = Vt.T @ np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cd - R @ cs


def robust_fit(src, dst, rounds=6):
    keep = np.ones(len(src), bool)
    for _ in range(rounds):
        R, t = kabsch(src[keep], dst[keep])
        res = np.linalg.norm(dst - (src @ R.T + t), axis=1)
        keep = res < max(0.3, 3.0 * np.median(res[keep]))
    return R, t, res


def analyse(radar, name, rng):
    rows = radar[radar["sensor"] == name]
    x, y = rows["x_cc"].astype(float), rows["y_cc"].astype(float)
    r, p = rows["r_sc"].astype(float), rows["phi_sc"].astype(float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(r) & np.isfinite(p) & (r > 0)
    x, y, r, p = x[ok], y[ok], r[ok], p[ok]
    sel = rng.choice(len(x), min(20000, len(x)), replace=False)
    dst, out = np.c_[x, y][sel], []
    for unit, scale in (("radians", 1.0), ("degrees", np.pi / 180.0)):
        for cname, fn in CONVENTIONS.items():
            R, t, res = robust_fit(fn(r[sel], p[sel] * scale), dst)
            out.append((np.median(res), np.percentile(res, 90), unit, cname, t, np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
    return sorted(out, key=lambda z: z[0])[:3], len(x)


files = sorted((ROOT / "train").glob("*.h5"))
if not files:
    raise FileNotFoundError(f"No HDF5 files in {ROOT / 'train'} - edit ROOT at the top of this script")
rng = np.random.default_rng(0)
for path in [files[0], files[len(files) // 2], files[-1]]:
    with h5py.File(path, "r") as f:
        radar = f["radar"][:]
    print(f"\n##### {path.name}")
    for sensor in np.unique(radar["sensor"]):
        name = sensor.decode(errors="replace").strip()
        best, n = analyse(radar, sensor, rng)
        print(f"--- sensor '{name}' ({n} points); top 3 models (smaller residual = better):")
        for med, p90, unit, cname, t, yaw in best:
            print(f"  {unit:8s} {cname}  origin=({t[0]:7.3f},{t[1]:7.3f}) m  yaw={yaw:7.2f} deg  "
                  f"median_res={med:.3f} m  p90_res={p90:.3f} m")
        print("  =>", "VALID model (median residual < 0.10 m)" if best[0][0] < 0.10 else "NOT VALID: no model fits")
print("\nDone. If VALID and the three files agree, use the mean of the two origins as SENSOR.")
