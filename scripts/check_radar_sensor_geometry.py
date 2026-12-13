from pathlib import Path
import h5py
import numpy as np

ROOT = Path.home() / "Datasets" / "RadarGhostDataset" / "original"

files = sorted((ROOT / "train").glob("*.h5"))
if not files:
    raise FileNotFoundError(f"No HDF5 files found in {ROOT / 'train'}")

conventions = {
    "cos(phi), sin(phi)": lambda r, p: (r * np.cos(p), r * np.sin(p)),
    "cos(phi), -sin(phi)": lambda r, p: (r * np.cos(p), -r * np.sin(p)),
    "sin(phi), cos(phi)": lambda r, p: (r * np.sin(p), r * np.cos(p)),
    "sin(phi), -cos(phi)": lambda r, p: (r * np.sin(p), -r * np.cos(p)),
}

print("File:", files[0])

with h5py.File(files[0], "r") as f:
    radar = f["radar"][:]

print("Radar records:", len(radar))

for sensor in np.unique(radar["sensor"]):
    name = sensor.decode(errors="replace").strip()
    rows = radar[radar["sensor"] == sensor]

    x = rows["x_cc"].astype(np.float64)
    y = rows["y_cc"].astype(np.float64)
    r = rows["r_sc"].astype(np.float64)
    p = rows["phi_sc"].astype(np.float64)

    valid = (
        np.isfinite(x) & np.isfinite(y) &
        np.isfinite(r) & np.isfinite(p) &
        (r > 0)
    )

    x, y, r, p = x[valid], y[valid], r[valid], p[valid]

    print(f"\n========== SENSOR: {name} ==========")
    print("Valid records:", len(x))

    results = []

    for label, fn in conventions.items():
        dx, dy = fn(r, p)

        # If this coordinate convention is correct, the estimated
        # sensor origin should remain approximately constant.
        ox = x - dx
        oy = y - dy

        mx = np.median(ox)
        my = np.median(oy)

        residual = np.sqrt((ox - mx)**2 + (oy - my)**2)

        results.append((
            np.median(residual),
            np.percentile(residual, 90),
            label, mx, my
        ))

    results.sort(key=lambda z: z[0])

    print("\nCoordinate-convention candidates (best first):")
    for med, p90, label, ox, oy in results:
        print(
            f"{label:24s} "
            f"origin=({ox: .4f}, {oy: .4f}) "
            f"median_error={med:.4f} m "
            f"p90_error={p90:.4f} m"
        )

print("\nGeometry diagnostic complete.")
