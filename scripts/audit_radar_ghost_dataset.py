from pathlib import Path
from collections import Counter, defaultdict

import h5py
import numpy as np


ROOT = Path.home() / "Datasets/RadarGhostDataset/original"
SPLITS = ["train", "val", "test"]


def decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def main():

    total_files = 0
    total_radar_records = 0
    total_frames = 0

    all_labels = Counter()
    all_sensors = Counter()
    all_mirrors = Counter()

    print("=" * 75)
    print("RADAR GHOST DATASET - FULL DATASET AUDIT")
    print("=" * 75)

    for split in SPLITS:

        folder = ROOT / split
        files = sorted(folder.glob("*.h5"))

        print(f"\n\n{'=' * 75}")
        print(f"SPLIT: {split.upper()}")
        print(f"HDF5 files: {len(files)}")
        print("=" * 75)

        split_records = 0
        split_frames = 0

        for file_path in files:

            with h5py.File(file_path, "r") as f:

                if "radar" not in f:
                    print("WARNING: no radar group:", file_path.name)
                    continue

                radar = f["radar"]

                frames = radar["frame"][:]
                labels = radar["label_id"][:]
                instances = radar["instance_id"][:]
                sensors = radar["sensor"][:]
                mirrors = radar["mirror"][:]
                readable = radar["human_readable_label"][:]

                record_count = len(radar)
                frame_ids, frame_counts = np.unique(
                    frames, return_counts=True
                )

                split_records += record_count
                split_frames += len(frame_ids)

                total_files += 1
                total_radar_records += record_count
                total_frames += len(frame_ids)

                for label_id, label_text in zip(labels, readable):
                    label = decode(label_text)
                    all_labels[(int(label_id), label)] += 1

                for sensor in sensors:
                    all_sensors[decode(sensor)] += 1

                for mirror in mirrors:
                    value = decode(mirror)
                    all_mirrors[value] += 1

                # Non-zero instance IDs are inspected separately.
                nonzero = instances[instances != 0]
                unique_nonzero = len(np.unique(nonzero))

                print(f"\nFile: {file_path.name}")
                print(f"  Radar records: {record_count}")
                print(f"  Frames: {len(frame_ids)}")
                print(
                    f"  Frame ID range: "
                    f"{frame_ids.min()} to {frame_ids.max()}"
                )
                print(
                    f"  Points/frame: min={frame_counts.min()}, "
                    f"median={np.median(frame_counts):.1f}, "
                    f"max={frame_counts.max()}"
                )
                print(
                    f"  Unique non-zero instance IDs "
                    f"(within this file): {unique_nonzero}"
                )

        print(f"\n{split.upper()} SUMMARY")
        print("Files:", len(files))
        print("Radar records:", split_records)
        print("Total distinct frame IDs across files:", split_frames)

    print("\n\n" + "=" * 75)
    print("OVERALL SUMMARY")
    print("=" * 75)

    print("Files inspected:", total_files)
    print("Radar records:", total_radar_records)
    print("Frame IDs counted within files:", total_frames)

    print("\nLABEL ID / LABEL MAPPING AND RECORD COUNTS")
    for (label_id, label), count in sorted(all_labels.items()):
        print(f"{label_id:6d} | {label:55s} | {count:12d}")

    print("\nRADAR SENSOR COUNTS")
    for sensor, count in sorted(all_sensors.items()):
        print(f"{sensor:15s} | {count}")

    print("\nMIRROR FIELD COUNTS")
    for mirror, count in sorted(all_mirrors.items()):
        print(f"{mirror:20s} | {count}")

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
