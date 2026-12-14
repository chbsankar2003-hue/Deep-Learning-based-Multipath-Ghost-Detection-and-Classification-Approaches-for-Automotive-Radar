"""
Leakage-safe temporal loader for View-of-Delft radar_5frames.

Seven radar features:
    x, y, z, RCS, radial_velocity, compensated_velocity, time

The time feature contains integer scan offsets:
    0  = current frame
   -1  = previous frame
   -2  = two frames earlier
   -3  = three frames earlier
   -4  = four frames earlier

Important:
A temporal point is retained only if its source frame belongs
to the same train/val/test split as the current frame.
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
        leakage_safe=True,
    ):
        self.root = Path(dataset_root)
        self.training = self.root / "training"
        self.split = split
        self.leakage_safe = leakage_safe

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        split_file = self.root / "ImageSets" / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        self.frame_ids = [
            x.strip()
            for x in split_file.read_text().splitlines()
            if x.strip()
        ]

        self.split_ids = set(self.frame_ids)

        # The source scan corresponding to each temporal offset
        # must also belong to this split.
        self.allowed_source_ids = self.split_ids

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
                f"Invalid seven-feature radar file: {path}, "
                f"number of values={data.size}"
            )

        return data.reshape(-1, 7)

    def filter_temporal_leakage(self, frame_id, points):
        """
        Keep only scans whose source frame belongs to this split.

        Example:
            Current frame 00545, point time=-1
            Source frame = 00544

        If 00544 belongs to another split, remove those points.
        """

        if not self.leakage_safe:
            return points, {
                "original": len(points),
                "retained": len(points),
                "removed": 0,
            }

        current_id = int(frame_id)

        offsets = np.rint(points[:, 6]).astype(np.int64)

        keep = np.zeros(len(points), dtype=bool)

        for offset in np.unique(offsets):

            source_id = current_id + int(offset)
            source_name = f"{source_id:05d}"

            if source_name in self.allowed_source_ids:
                keep |= offsets == offset

        filtered = points[keep]

        return filtered, {
            "original": len(points),
            "retained": len(filtered),
            "removed": len(points) - len(filtered),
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

        points, filter_stats = self.filter_temporal_leakage(
            frame_id,
            raw,
        )

        annotations = self.load_annotations(frame_id)
        poses = self.load_pose(frame_id)

        return {
            "frame_id": frame_id,
            "points": torch.from_numpy(points.copy()),
            "annotations": annotations,
            "poses": poses,
            "filter_stats": filter_stats,
        }
