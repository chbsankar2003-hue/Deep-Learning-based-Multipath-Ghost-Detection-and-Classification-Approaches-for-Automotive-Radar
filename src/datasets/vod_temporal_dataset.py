"""
View-of-Delft radar_5frames loader.

Features:
    x, y, z, RCS, radial_velocity, compensated_velocity, time

Temporal offsets:
     0 = current radar scan
    -1 = previous radar scan
    -2 = two scans earlier
    -3 = three scans earlier
    -4 = four scans earlier

The exact mapping from historical radar scans to dataset frame IDs
has not yet been verified.

Therefore leakage_safe=True uses only time=0. This conservatively
excludes all historical scans and avoids cross-split history reuse
without claiming that scan provenance has been established.
"""

from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset


FEATURE_NAMES = [
    "x",
    "y",
    "z",
    "RCS",
    "radial_velocity",
    "compensated_velocity",
    "time",
]


class VoDTemporalDataset(Dataset):

    def __init__(
        self,
        dataset_root,
        split="train",
        leakage_safe=False,
    ):
        self.root = Path(dataset_root)
        self.training = self.root / "training"
        self.split = split
        self.leakage_safe = bool(leakage_safe)

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        split_file = self.root / "ImageSets" / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        self.frame_ids = [
            line.strip()
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

        # Historical scan-to-frame provenance is not established.
        self.temporal_provenance_verified = False

    def __len__(self):
        return len(self.frame_ids)

    def radar_path(self, frame_id):
        return self.training / "velodyne" / f"{frame_id}.bin"

    def load_raw_points(self, frame_id):
        path = self.radar_path(frame_id)

        if not path.exists():
            raise FileNotFoundError(path)

        data = np.fromfile(path, dtype=np.float32)

        if data.size % 7:
            raise ValueError(
                f"Invalid seven-feature radar file: {path}; "
                f"number of values={data.size}"
            )

        return data.reshape(-1, 7)

    @staticmethod
    def prepare_points(points, leakage_safe=False):
        original = len(points)

        if not leakage_safe:
            return points, {
                "original": original,
                "retained": original,
                "removed": 0,
                "filter_applied": False,
                "filter_mode": "all_five_scans",
                "provenance_verified": False,
            }

        # Conservative policy: retain only the current scan.
        current_scan_mask = np.isclose(points[:, 6], 0.0)
        filtered = points[current_scan_mask]

        return filtered, {
            "original": original,
            "retained": len(filtered),
            "removed": original - len(filtered),
            "filter_applied": True,
            "filter_mode": "current_scan_only",
            "provenance_verified": False,
        }

    def load_annotations(self, frame_id):
        path = self.training / "label_3" / f"{frame_id}.txt"

        if not path.exists():
            return []

        annotations = []

        for line in path.read_text().splitlines():
            fields = line.split()
            if fields:
                annotations.append(fields)

        return annotations

    def load_pose(self, frame_id):
        path = self.training / "pose" / f"{frame_id}.json"

        if not path.exists():
            return {}

        result = {}

        for line in path.read_text().splitlines():
            if line.strip():
                result.update(json.loads(line))

        matrices = {}

        for name, value in result.items():
            matrix = np.asarray(value, dtype=np.float64).reshape(4, 4)
            matrices[name] = matrix

        return matrices

    def __getitem__(self, index):
        frame_id = self.frame_ids[index]

        raw = self.load_raw_points(frame_id)
        points, filter_stats = self.prepare_points(
            raw,
            leakage_safe=self.leakage_safe,
        )

        annotations = self.load_annotations(frame_id)
        poses = self.load_pose(frame_id)

        return {
            "frame_id": frame_id,
            "points": torch.from_numpy(points.copy()),
            "annotations": annotations,
            "poses": poses,
            "filter_stats": filter_stats,
            "temporal_provenance_verified": False,
            "leakage_safe_current_scan_only": self.leakage_safe,
        }
