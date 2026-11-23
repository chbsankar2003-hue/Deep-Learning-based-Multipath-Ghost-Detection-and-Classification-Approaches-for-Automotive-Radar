"""
PyTorch dataset loader for the View-of-Delft 5-scan radar dataset.

Loads:
    - 7-feature radar point clouds
    - Object annotations from label_3
    - Pose transformations from JSON Lines files

This loader preserves the original annotations.
It does not create multipath ghost labels.
"""

import json
from pathlib import Path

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


class VoDRadarDataset(Dataset):

    def __init__(self, dataset_root, split="train"):

        self.dataset_root = Path(dataset_root)
        self.training_dir = self.dataset_root / "training"
        self.split = split

        # Find the requested split file.
        split_file = self.dataset_root / "ImageSets" / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}"
            )

        self.frame_ids = [
            line.strip()
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

        print(f"Loaded {len(self.frame_ids)} frame IDs for {split} split.")

    def __len__(self):

        return len(self.frame_ids)

    def load_radar(self, frame_id):

        radar_path = (
            self.training_dir / "velodyne" / f"{frame_id}.bin"
        )

        if not radar_path.exists():
            raise FileNotFoundError(radar_path)

        points = np.fromfile(radar_path, dtype=np.float32)

        if points.size % 7 != 0:
            raise ValueError(
                f"Unexpected radar feature count in {radar_path}"
            )

        points = points.reshape(-1, 7)

        return torch.from_numpy(points.copy())

    def load_annotations(self, frame_id):

        label_path = (
            self.training_dir / "label_3" / f"{frame_id}.txt"
        )

        if not label_path.exists():
            return []

        lines = label_path.read_text().splitlines()

        # Keep original annotation fields for now.
        return [
            line.split()
            for line in lines
            if line.strip()
        ]

    def load_pose(self, frame_id):

        pose_path = (
            self.training_dir / "pose" / f"{frame_id}.json"
        )

        if not pose_path.exists():
            return {}

        pose_records = {}

        # Pose files contain one JSON object per line.
        with open(pose_path, "r") as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)

                for name, values in record.items():

                    matrix = np.asarray(
                        values,
                        dtype=np.float64
                    ).reshape(4, 4)

                    pose_records[name] = matrix

        return pose_records

    def __getitem__(self, index):

        frame_id = self.frame_ids[index]

        points = self.load_radar(frame_id)

        annotations = self.load_annotations(frame_id)

        poses = self.load_pose(frame_id)

        sample = {
            "frame_id": frame_id,
            "points": points,
            "annotations": annotations,
            "poses": poses,
        }

        return sample
