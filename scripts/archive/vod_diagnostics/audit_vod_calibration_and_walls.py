from pathlib import Path
from collections import Counter
import json

import numpy as np

from scipy.spatial import cKDTree

from src.datasets.vod_temporal_dataset import VoDTemporalDataset
from src.geometry.vod_wall_reflectors import extract_wall_candidates


BASE = Path.home() / "Downloads/view_of_delft_PUBLIC(4)"
ROOT = BASE / "radar_5frames"

OUT = Path("outputs/vod")
OUT.mkdir(parents=True, exist_ok=True)


def read_calibration(frame_id):

    path = ROOT / "training/calib" / f"{frame_id}.txt"

    if not path.exists():
        raise FileNotFoundError(path)

    result = {}

    for line in path.read_text().splitlines():

        if ":" not in line:
            continue

        key, value = line.split(":", 1)

        try:
            result[key.strip()] = np.asarray(
                [float(x) for x in value.split()],
                dtype=np.float64,
            )
        except ValueError:
            continue

    return result


def get_radar_to_camera(calib):

    if "Tr_velo_to_cam" not in calib:
        raise KeyError(
            "Tr_velo_to_cam missing. "
            f"Available keys: {list(calib)}"
        )

    T = np.eye(4)

    T[:3, :] = calib["Tr_velo_to_cam"].reshape(3, 4)

    if "R0_rect" in calib:
        R = np.eye(4)
        R[:3, :3] = calib["R0_rect"].reshape(3, 3)
        T = R @ T

    return T


def transform_points(xyz, T):

    homogeneous = np.column_stack([
        xyz,
        np.ones(len(xyz)),
    ])

    return (T @ homogeneous.T).T[:, :3]


def parse_annotations(path):

    annotations = []

    if not path.exists():
        return annotations

    for line in path.read_text().splitlines():

        f = line.split()

        if len(f) != 16:
            continue

        try:
            annotations.append({
                "class": f[0],
                "track_id": int(float(f[1])),
                "occlusion": int(float(f[2])),
                "dimensions_hwl": [
                    float(f[8]),
                    float(f[9]),
                    float(f[10]),
                ],
                "center_camera": [
                    float(f[11]),
                    float(f[12]),
                    float(f[13]),
                ],
                "rotation": float(f[14]),
            })
        except (ValueError, IndexError):
            continue

    return annotations


print("=" * 85)
print("1. VOD RADAR-TO-CAMERA CALIBRATION")
print("=" * 85)

fid = "00544"

calib = read_calibration(fid)

print("Calibration keys:", list(calib))

for key, value in calib.items():
    print(key, "shape:", value.shape)

T = get_radar_to_camera(calib)

print("\nRadar-to-camera transformation:")
print(np.round(T, 6))

print("Rotation determinant:", np.linalg.det(T[:3, :3]))

ds = VoDTemporalDataset(
    ROOT,
    split="train",
    leakage_safe=True,
)

sample = ds[ds.frame_ids.index(fid)]

points = sample["points"].numpy()

camera_xyz = transform_points(
    points[:, :3],
    T,
)

print("\nRadar points:", len(points))
print("Radar XYZ range:")
print("Min:", np.round(points[:, :3].min(axis=0), 3))
print("Max:", np.round(points[:, :3].max(axis=0), 3))

print("\nTransformed camera XYZ range:")
print("Min:", np.round(camera_xyz.min(axis=0), 3))
print("Max:", np.round(camera_xyz.max(axis=0), 3))

annotations = parse_annotations(
    ROOT / "training/label_3" / f"{fid}.txt"
)

print("\nAnnotations:", len(annotations))

print("\nNearest radar point to each annotated 3D object centre:")
print("-" * 85)

tree = cKDTree(camera_xyz)

for ann in annotations:

    center = np.asarray(
        ann["center_camera"],
        dtype=np.float64,
    )

    distance, index = tree.query(center, k=1)

    print(
        f"{ann['class']:18s} "
        f"track={ann['track_id']:5d} "
        f"center={np.round(center, 2)} "
        f"nearest={distance:.3f}m "
        f"radar_point={np.round(camera_xyz[index], 2)}"
    )

print("\n" + "=" * 85)
print("2. TEMPORAL STATIC LINEAR REFLECTOR CANDIDATES")
print("=" * 85)

summary = {}

for split, n_frames in [
    ("train", 200),
    ("val", 100),
]:

    ds = VoDTemporalDataset(
        ROOT,
        split=split,
        leakage_safe=True,
    )

    n_frames = min(n_frames, len(ds))

    total_points = 0
    total_candidates = 0
    total_lines = 0
    persistent_lines = 0

    offset_candidates = Counter()
    examples = []

    for i in range(n_frames):

        sample = ds[i]

        points = sample["points"].numpy()

        candidates, lines = extract_wall_candidates(points)

        total_points += len(points)
        total_candidates += len(candidates)
        total_lines += len(lines)

        for offset, count in zip(
            *np.unique(
                np.rint(candidates[:, 6]).astype(int),
                return_counts=True,
            )
        ) if len(candidates) else []:

            offset_candidates[int(offset)] += int(count)

        for line in lines:

            if line["persistent_across_scans"]:
                persistent_lines += 1

        if i < 10:
            examples.append({
                "frame_id": sample["frame_id"],
                "points": int(len(points)),
                "static_candidates": int(len(candidates)),
                "lines": lines,
            })

    summary[split] = {
        "frames_examined": n_frames,
        "total_radar_points": total_points,
        "static_candidates": total_candidates,
        "line_candidates": total_lines,
        "persistent_line_candidates": persistent_lines,
        "candidate_points_by_offset": dict(offset_candidates),
        "examples": examples,
    }

    print(f"\n{split.upper()}")
    print("Frames:", n_frames)
    print("Radar points:", total_points)
    print("Static candidates:", total_candidates)
    print("Linear candidates:", total_lines)
    print("Persistent across scans:", persistent_lines)
    print("Candidates by temporal offset:", dict(offset_candidates))

path = OUT / "calibration_wall_audit.json"

path.write_text(
    json.dumps(summary, indent=2)
)

print("\nSaved:", path)
print("\nCALIBRATION AND WALL AUDIT COMPLETE")
