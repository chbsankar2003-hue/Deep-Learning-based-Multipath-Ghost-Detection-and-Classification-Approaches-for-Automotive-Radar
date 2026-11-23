"""
Inspect one or more View-of-Delft radar samples.

This script reads radar point clouds, annotations, images and pose
metadata. It does not modify the dataset.
"""

import argparse
import json
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "x",
    "y",
    "z",
    "RCS",
    "radial_velocity",
    "compensated_velocity",
    "time",
]


def inspect_sample(dataset_root, frame_id):

    training_dir = dataset_root / "training"

    print("\n" + "=" * 65)
    print(f"INSPECTING FRAME: {frame_id}")
    print("=" * 65)

    # 1. Read radar point cloud
    radar_path = training_dir / "velodyne" / f"{frame_id}.bin"

    if not radar_path.exists():
        print("Radar file missing:", radar_path)
        return

    points = np.fromfile(radar_path, dtype=np.float32)

    if points.size % 7 != 0:
        print("ERROR: Radar data cannot be reshaped into seven features.")
        return

    points = points.reshape(-1, 7)

    print("\nRADAR INFORMATION")
    print("------------------")
    print("Number of points:", len(points))
    print("Number of features:", points.shape[1])

    for index, name in enumerate(FEATURE_NAMES):
        values = points[:, index]

        print(
            f"{name:25s} "
            f"min={values.min():10.3f} "
            f"max={values.max():10.3f} "
            f"mean={values.mean():10.3f}"
        )

    print("\nFirst five radar points:")
    print(points[:5])

    print("\nScan-time distribution:")
    times, counts = np.unique(points[:, 6], return_counts=True)

    for time_value, count in zip(times, counts):
        print(f"Time {time_value:8.3f}: {count} points")

    # 2. Read annotations
    label_path = training_dir / "label_3" / f"{frame_id}.txt"

    print("\nANNOTATION INFORMATION")
    print("----------------------")

    if label_path.exists():
        labels = label_path.read_text().strip().splitlines()

        print("Number of annotated objects:", len(labels))

        for line in labels[:5]:
            fields = line.split()
            print("Class:", fields[0], "| Fields:", len(fields))
            print(" ", line)
    else:
        print("Annotation file not available.")

    # 3. Check image
    image_path = training_dir / "image_2" / f"{frame_id}.jpg"

    print("\nIMAGE INFORMATION")
    print("-----------------")
    print("Image exists:", image_path.exists())

    if image_path.exists():
        print("Image size:", image_path.stat().st_size, "bytes")

       # 4. Read pose JSON Lines
    pose_path = training_dir / "pose" / f"{frame_id}.json"

    print("\nPOSE INFORMATION")
    print("----------------")

    if pose_path.exists():

        # Each line is a separate JSON object.
        pose_records = []

        with open(pose_path, "r") as file:
            for line in file:
                if line.strip():
                    pose_records.append(json.loads(line))

        print("Number of pose records:", len(pose_records))

        for record in pose_records:
            for name, values in record.items():

                matrix = np.array(values).reshape(4, 4)

                print(f"\n{name}:")
                print(matrix)

    else:
        print("Pose file not available.")

def main():

    parser = argparse.ArgumentParser(
        description="Inspect a View-of-Delft radar sample."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the radar_5frames dataset directory."
    )

    parser.add_argument(
        "--frame",
        type=str,
        default="00544",
        help="Frame ID to inspect."
    )

    args = parser.parse_args()

    inspect_sample(args.dataset, args.frame)


if __name__ == "__main__":
    main()
