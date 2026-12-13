from pathlib import Path
import csv
import h5py
import numpy as np

from src.geometry.reflectors import fit_walls_ransac

ROOT = Path.home() / "Datasets/RadarGhostDataset/original/train"
FILE = ROOT / "scenario-01_sequence-01_cycl_train.h5"

OUT = Path("outputs/pagnn_development")
OUT.mkdir(parents=True, exist_ok=True)

print("Radar-only reflector extraction diagnostic")
print("File:", FILE)

results = []

with h5py.File(FILE, "r") as f:
    radar = f["radar"][:]

frames = np.unique(radar["frame"])

for frame in frames:
    rows = radar[radar["frame"] == frame]

    labels = np.char.decode(
        rows["human_readable_label"], errors="replace"
    )

    # Only static background radar returns.
    mask = (
        (labels == "background")
        & (np.abs(rows["vr_sc"]) < 0.5)
        & np.isfinite(rows["x_cc"])
        & np.isfinite(rows["y_cc"])
    )

    points = np.column_stack((
        rows["x_cc"][mask],
        rows["y_cc"][mask]
    ))

    if len(points) < 15:
        continue

    walls = fit_walls_ransac(
        points,
        dist_thresh=0.15,
        min_inliers=15,
        min_length=2.0,
        max_walls=8,
        iters=300,
        seed=42
    )

    results.append({
        "frame": int(frame),
        "background_static_points": len(points),
        "walls": walls
    })

print("\n========== REFLECTOR EXTRACTION RESULTS ==========")

total_points = 0
total_walls = 0

for result in results:
    frame = result["frame"]
    points = result["background_static_points"]
    walls = result["walls"]

    total_points += points
    total_walls += len(walls)

    print(
        f"\nFrame {frame}: "
        f"{points} static background points, "
        f"{len(walls)} candidate reflectors"
    )

    for i, wall in enumerate(walls):
        print(
            f"  Wall {i+1}: "
            f"p0={np.round(wall['p0'], 3)}, "
            f"normal={np.round(wall['n'], 3)}, "
            f"length={wall['t_max'] - wall['t_min']:.2f} m"
        )

print("\n========== SUMMARY ==========")
print("Frames processed:", len(results))
print("Total static background points:", total_points)
print("Total candidate reflector segments:", total_walls)

if results:
    print(
        "Average reflectors/frame:",
        round(total_walls / len(results), 2)
    )

with open(OUT / "radar_reflector_diagnostic.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "frame",
        "static_background_points",
        "candidate_reflectors"
    ])

    for result in results:
        writer.writerow([
            result["frame"],
            result["background_static_points"],
            len(result["walls"])
        ])

print("\nSaved:", OUT / "radar_reflector_diagnostic.csv")
print("\nDiagnostic complete.")
