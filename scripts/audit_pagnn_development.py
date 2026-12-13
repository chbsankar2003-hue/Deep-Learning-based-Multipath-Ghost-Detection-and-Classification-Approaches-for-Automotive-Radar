from pathlib import Path
from collections import Counter
import importlib.util
import random

import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.geometry.reflectors import (
    select_static,
    fit_walls_ransac,
)
from src.geometry.mirror import (
    mirror_point,
    ghost_candidates,
    position_from_range_az,
)

print("\n========== ENVIRONMENT ==========")
print("Python/PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

for package in ["scipy", "sklearn", "cv2", "h5py", "matplotlib"]:
    print(package, ":", bool(importlib.util.find_spec(package)))

print("\n========== CHECKPOINTS ==========")

for p in [
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth",
    "outputs/stage2_v1_1000frames/best_model.pth",
    "outputs/stage2_v2_three_class/best_model.pth",
]:
    path = Path(p)
    print(path, "exists:", path.exists(),
          "size_MB:", round(path.stat().st_size / 1e6, 3)
          if path.exists() else "-")

print("\n========== DATASET AUDIT ==========")

random.seed(42)
np.random.seed(42)

for split in ["train", "val", "test"]:
    ds = RadarGhostDataset(split=split)

    indices = sorted(set([
        0,
        len(ds) // 4,
        len(ds) // 2,
        3 * len(ds) // 4,
        len(ds) - 1,
    ]))

    print(f"\n--- {split}: {len(ds)} frames; inspecting {len(indices)} ---")

    total_labels = Counter()
    sensor_counts = Counter()
    mirror_counts = Counter()
    static_counts = Counter()
    wall_counts = []

    for idx in indices:
        sample = ds[idx]

        x = sample["features"].numpy()
        labels = sample["labels"]["target_label"].numpy()
        ids = sample["instance_ids"].numpy()

        total_labels.update(labels.tolist())
        sensor_counts.update(sample["sensor"].tolist())
        mirror_counts.update(sample["mirror"].tolist())

        static = select_static(x[:, :2], x[:, 2], 0.5)
        static_counts["static_v_lt_0.5"] += int(static.sum())
        static_counts["total_points"] += len(x)

        walls = fit_walls_ransac(
            x[static, :2],
            dist_thresh=0.15,
            min_inliers=8,
            min_length=1.5,
            max_walls=8,
            iters=150,
            seed=42,
        )
        wall_counts.append(len(walls))

        print(
            f"frame={sample['frame_id']} "
            f"points={len(x)} "
            f"real={(labels == 1).sum()} "
            f"ghost={(labels == 2).sum()} "
            f"background={(labels == 0).sum()} "
            f"ignored={(labels == -1).sum()} "
            f"instances={len(set(ids[ids > 0]))} "
            f"static={static.sum()} "
            f"walls={len(walls)}"
        )

        if len(x):
            print(
                "  x/y range:",
                np.round(x[:, :2].min(axis=0), 2),
                np.round(x[:, :2].max(axis=0), 2),
                "| velocity range:",
                np.round([x[:, 2].min(), x[:, 2].max()], 2),
            )

    print("Sampled label totals:", dict(total_labels))
    print("Sampled sensor values:", sensor_counts.most_common(10))
    print("Sampled mirror values:", mirror_counts.most_common(15))
    print("Static point ratio:",
          round(static_counts["static_v_lt_0.5"] /
                max(static_counts["total_points"], 1), 4))
    print("Detected wall counts per frame:", wall_counts)

print("\n========== MIRROR GEOMETRY TEST ==========")

wall_p0 = np.array([5.0, -5.0])
wall_n = np.array([-1.0, 0.0])
object_xy = np.array([8.0, 0.0])

mirrored = mirror_point(object_xy, wall_p0, wall_n)
print("Original point:", object_xy)
print("Mirrored point:", mirrored)

candidate = ghost_candidates(
    object_xy,
    wall_p0,
    wall_n,
    sensor=(0.0, 0.0),
    v_o=np.array([0.0, 0.0]),
)

print("Ghost geometry result:")
if candidate is None:
    print("No valid reflection path for this test configuration.")
else:
    for key, value in candidate.items():
        print(key, "=", value)

print("\n========== DATASET ROOT ==========")
print(Path.home() / "Datasets/RadarGhostDataset/original")

print("\n========== AUDIT COMPLETE ==========")
