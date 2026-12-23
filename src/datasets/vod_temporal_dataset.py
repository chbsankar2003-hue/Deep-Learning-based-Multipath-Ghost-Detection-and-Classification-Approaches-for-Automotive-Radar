"""
View-of-Delft radar_5frames loader.

Radar features:
    x, y, z, RCS, radial_velocity, compensated_velocity, time

The time feature is a radar-scan offset:
     0 = latest radar scan
    -1 = previous radar scan
    -2 = two radar scans earlier
    -3 = three radar scans earlier
    -4 = four radar scans earlier

IMPORTANT:
The public dataset files inspected so far do not provide a verified
mapping from these radar scan offsets to synchronized dataset frame IDs.

Consequently, this loader preserves all supplied temporal points and
does NOT claim to perform cross-split leakage filtering.

A verified scan-to-frame/sequence mapping is required before such
filtering can be implemented correctly.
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

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        if leakage_safe:
            raise NotImplementedError(
                "Verified VoD radar-scan-to-frame provenance is not "
                "available. Cross-split temporal filtering cannot "
                "currently be guaranteed."
            )

        split_file = self.root / "ImageSets" / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        self.frame_ids = [
            line.strip()
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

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
    def prepare_points(points):
        """
        Preserve all radar scans.

        No scan-to-frame ownership inference is performed because
        the required synchronization mapping is not available.
        """
        return points, {
            "original": len(points),
            "retained": len(points),
            "removed": 0,
            "filter_applied": False,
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

        # VoD pose files contain JSON objects on separate lines.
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
        points, filter_stats = self.prepare_points(raw)

        annotations = self.load_annotations(frame_id)
        poses = self.load_pose(frame_id)

        return {
            "frame_id": frame_id,
            "points": torch.from_numpy(points.copy()),
            "annotations": annotations,
            "poses": poses,
            "filter_stats": filter_stats,
            "temporal_provenance_verified": False,
        }
