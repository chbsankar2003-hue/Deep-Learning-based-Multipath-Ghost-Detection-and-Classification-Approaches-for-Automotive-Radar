from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class RadarGhostDataset(Dataset):
    """
    Radar Ghost Dataset loader.

    One item represents one radar frame from one HDF5 sequence.

    Point labels:
        0  = background
        1  = real object
        2  = multipath ghost
       -1  = ignored / uncertain / sketchy

    Stage-1 target:
        0  = background
        1  = target point (real or ghost)
       -1  = ignored
    """

    SPLITS = ("train", "val", "test")

    def __init__(self, root=None, split="train"):

        if split not in self.SPLITS:
            raise ValueError(f"Unknown split: {split}")

        self.root = (
            Path(root)
            if root is not None
            else Path.home() / "Datasets/RadarGhostDataset/original"
        )

        self.split = split
        self.folder = self.root / split

        if not self.folder.exists():
            raise FileNotFoundError(self.folder)

        self.files = sorted(self.folder.glob("*.h5"))

        if not self.files:
            raise RuntimeError(f"No HDF5 files found in {self.folder}")

        self.samples = []
        self._build_frame_index()

    def _build_frame_index(self):

        print(f"Indexing {self.split} sequences...")

        for file_path in self.files:

            with h5py.File(file_path, "r") as f:

                if "radar" not in f:
                    raise KeyError(f"No radar dataset in {file_path}")

                frame_ids = f["radar"]["frame"][:]

                for frame_id in np.unique(frame_ids):

                    indices = np.flatnonzero(frame_ids == frame_id)

                    self.samples.append(
                        (file_path, int(frame_id), indices)
                    )

        print(f"Sequences indexed: {len(self.files)}")
        print(f"Frames indexed: {len(self.samples)}")

    @staticmethod
    def decode_text(value):

        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip()

        return str(value).strip()

    @staticmethod
    def decode_labels(raw_labels, human_labels):

        raw = np.asarray(raw_labels, dtype=np.int64)
        human_labels = np.asarray(human_labels)

        if len(raw) != len(human_labels):
            raise ValueError(
                "Numeric labels and human-readable labels have different lengths"
            )

        n = len(raw)

        target_label = np.full(n, -1, dtype=np.int64)
        stage1_target = np.full(n, -1, dtype=np.int64)

        real_object = np.zeros(n, dtype=bool)
        ghost_object = np.zeros(n, dtype=bool)
        sketchy = np.zeros(n, dtype=bool)

        class_id = (np.abs(raw) // 1000) % 10
        main_id = (np.abs(raw) // 100) % 10
        bounce_type = (np.abs(raw) // 10) % 10
        bounce_order = np.abs(raw) % 10

        for i, raw_label in enumerate(human_labels):

            label = str(raw_label).strip().lower()

            is_sketchy = (
                "sketchy" in label
                or raw[i] < -2
            )

            if is_sketchy or raw[i] in (-1, -2):
                sketchy[i] = True
                target_label[i] = -1
                stage1_target[i] = -1
                continue

            if raw[i] == 0 or label == "background":
                target_label[i] = 0
                stage1_target[i] = 0
                continue

            # Real-object annotations, including other-object labels.
            if "real-object" in label:

                real_object[i] = True
                target_label[i] = 1

                # Real-object points are positive examples for Stage-1 target detection.
                stage1_target[i] = 1
                continue

            # All explicitly annotated multipath/bounce categories.
            if (
                "multi-path-reflection" in label
                or "bounce" in label
            ):

                ghost_object[i] = True
                target_label[i] = 2
                stage1_target[i] = 1
                continue

            # Unrecognised annotations remain ignored.
            target_label[i] = -1
            stage1_target[i] = -1

        return {
            "raw_label_id": raw,
            "class_id": class_id,
            "main_id": main_id,
            "bounce_type": bounce_type,
            "bounce_order": bounce_order,
            "sketchy": sketchy,
            "real_object": real_object,
            "ghost_object": ghost_object,
            "target_label": target_label,
            "stage1_target": stage1_target,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        file_path, frame_id, indices = self.samples[index]

        with h5py.File(file_path, "r") as f:
            records = f["radar"][indices]

        x = np.asarray(records["x_cc"], dtype=np.float32)
        y = np.asarray(records["y_cc"], dtype=np.float32)
        velocity = np.asarray(records["vr_sc"], dtype=np.float32)
        amplitude = np.asarray(records["amp"], dtype=np.float32)

        features = np.column_stack(
            [x, y, velocity, amplitude]
        ).astype(np.float32)

        human_labels = np.asarray(
            [
                self.decode_text(v)
                for v in records["human_readable_label"]
            ]
        )

        labels = self.decode_labels(
            records["label_id"],
            human_labels
        )

        instance_ids = np.asarray(
            records["instance_id"],
            dtype=np.int64
        )

        sensors = np.asarray(
            [
                self.decode_text(v)
                for v in records["sensor"]
            ]
        )

        mirrors = np.asarray(
            [
                self.decode_text(v)
                for v in records["mirror"]
            ]
        )

        uuids = np.asarray(
            [
                self.decode_text(v)
                for v in records["uuid"]
            ]
        )

        if not np.isfinite(features).all():
            raise ValueError(
                f"Non-finite radar features in {file_path.name}, frame {frame_id}"
            )

        return {
            "features": torch.from_numpy(features),
            "frame_id": frame_id,
            "sequence": file_path.name,
            "instance_ids": torch.from_numpy(instance_ids),
            "sensor": sensors,
            "mirror": mirrors,
            "human_readable_label": human_labels,
            "uuid": uuids,
            "labels": {
                key: torch.from_numpy(value)
                for key, value in labels.items()
            },
        }
