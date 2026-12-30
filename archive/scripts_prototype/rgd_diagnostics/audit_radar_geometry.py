from collections import Counter
from pathlib import Path
import random

import numpy as np

from src.datasets.radar_ghost_dataset import RadarGhostDataset

random.seed(42)
np.random.seed(42)

print("\n========== FRAME STRUCTURE ==========")
ds = RadarGhostDataset(split="train")
sample = ds[0]
print("Sample keys:", list(sample.keys()))
print("Label keys:", list(sample["labels"].keys()))
for key, value in sample.items():
    if key == "labels":
        continue
    if hasattr(value, "shape"):
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")
    else:
        print(f"{key}: {value!r}")

print("\n========== RADIAL VELOCITY DISTRIBUTION ==========")

for split, n_samples in [("train", 300), ("val", 200), ("test", 200)]:
    ds = RadarGhostDataset(split=split)
    indices = random.sample(range(len(ds)), min(n_samples, len(ds)))

    all_vr = []
    class_vr = {0: [], 1: [], 2: []}
    class_xy = {0: [], 1: [], 2: []}
    labels_total = Counter()
    sensor_all = Counter()
    mirror_all = Counter()
    ghost_metadata = []
    ghost_frames = 0

    for idx in indices:
        s = ds[idx]
        x = s["features"].numpy()
        y = s["labels"]["target_label"].numpy()

        if len(x) == 0:
            continue

        vr = x[:, 2]
        all_vr.extend(vr.tolist())
        labels_total.update(y.tolist())

        for cls in (0, 1, 2):
            mask = y == cls
            if mask.any():
                class_vr[cls].extend(vr[mask].tolist())
                class_xy[cls].extend(x[mask, :2].tolist())

        sensor = s.get("sensor", "<missing>")
        mirror = s.get("mirror", "<missing>")
        sensor_all.update([str(sensor)])
        mirror_all.update([str(mirror)])

        ghost_mask = y == 2
        if ghost_mask.any():
            ghost_frames += 1
            if len(ghost_metadata) < 20:
                ghost_ids = s["instance_ids"].numpy()[ghost_mask]
                ghost_metadata.append({
                    "index": idx,
                    "frame_id": s.get("frame_id", "<missing>"),
                    "sensor": sensor,
                    "mirror": mirror,
                    "ghost_points": int(ghost_mask.sum()),
                    "ghost_instance_ids": np.unique(ghost_ids).tolist(),
                    "ghost_xy_min": np.round(x[ghost_mask, :2].min(axis=0), 2).tolist(),
                    "ghost_xy_max": np.round(x[ghost_mask, :2].max(axis=0), 2).tolist(),
                })

    all_vr = np.asarray(all_vr)
    print(f"\n--- {split}: sampled {len(indices)} frames ---")
    print("Label counts:", dict(labels_total))
    print("Frames containing labelled ghosts:", ghost_frames)
    print("Sensor metadata:", sensor_all.most_common(10))
    print("Mirror metadata:", mirror_all.most_common(20))

    if len(all_vr):
        print("All radial velocity quantiles:")
        for q in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
            print(f"  {q:>3}%: {np.percentile(all_vr, q):.4f}")
        print("Fraction |vr| < 0.5:", round(float(np.mean(np.abs(all_vr) < 0.5)), 5))
        print("Fraction |vr| < 1.0:", round(float(np.mean(np.abs(all_vr) < 1.0)), 5))
        print("Fraction |vr| < 2.0:", round(float(np.mean(np.abs(all_vr) < 2.0)), 5))

    for cls in (0, 1, 2):
        v = np.asarray(class_vr[cls])
        xy = np.asarray(class_xy[cls])
        if len(v):
            print(f"Class {cls}: points={len(v)}, "
                  f"vr median={np.median(v):.3f}, "
                  f"|vr|<0.5={np.mean(np.abs(v)<0.5):.4f}")
            print("  XY min/max:",
                  np.round(xy.min(axis=0), 2).tolist(),
                  np.round(xy.max(axis=0), 2).tolist())

    print("\nExamples of frames containing ghosts:")
    for item in ghost_metadata:
        print(item)

print("\n========== GEOMETRY SOURCE ==========")
for filename in [
    "src/geometry/reflectors.py",
    "src/geometry/mirror.py",
]:
    print(f"\n----- {filename} -----")
    print(Path(filename).read_text())

print("\n========== DATASET LOADER SOURCE (RELEVANT PARTS) ==========")
loader = Path("src/datasets/radar_ghost_dataset.py").read_text().splitlines()
for i, line in enumerate(loader):
    if any(term in line.lower() for term in [
        "sensor", "mirror", "target_label", "instance_ids",
        "frame_id", "features", "return {"
    ]):
        start = max(0, i - 3)
        end = min(len(loader), i + 6)
        print(f"\n--- lines {start + 1}-{end} ---")
        for j in range(start, end):
            print(f"{j + 1:4}: {loader[j]}")

print("\n========== GEOMETRY AUDIT COMPLETE ==========")
