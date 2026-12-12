"""
Dataset-wide audit of Radar Ghost Dataset HDF5 files.

Read-only:
- Counts radar detections.
- Counts label IDs and human-readable labels.
- Counts detections by radar sensor.
- Inspects frames and instance IDs.
- Reports uncertain, ignored and noise annotations.
- Saves a text report under docs/.
"""

from pathlib import Path
from collections import Counter
import h5py
import numpy as np

ROOT = Path.home() / "Datasets/RadarGhostDataset/original"
OUTPUT = Path("docs/radar_ghost_hdf5_audit.txt")

SPLITS = ["train", "val", "test"]


def decode(value):
    """Convert HDF5 byte strings into readable Python strings."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").rstrip("\x00")
    return str(value)


def audit_split(split):
    directory = ROOT / split
    files = sorted(directory.glob("*.h5"))

    total_detections = 0
    total_frames = 0

    label_counts = Counter()
    readable_counts = Counter()
    sensor_counts = Counter()
    class_counts = Counter()
    instance_counts = Counter()

    uncertain_count = 0
    group_count = 0

    file_details = []

    for file_path in files:

        with h5py.File(file_path, "r") as f:

            radar = f["radar"][:]

            if radar.dtype.names is None:
                raise ValueError(
                    f"{file_path.name}: radar data is not a structured array"
                )

            required = {
                "frame",
                "sensor",
                "label_id",
                "instance_id",
                "human_readable_label",
            }

            missing = required - set(radar.dtype.names)

            if missing:
                raise ValueError(
                    f"{file_path.name}: missing fields {missing}"
                )

            n = len(radar)
            frames = np.unique(radar["frame"])

            total_detections += n
            total_frames += len(frames)

            label_counts.update(
                map(int, radar["label_id"])
            )

            readable_counts.update(
                decode(x) for x in radar["human_readable_label"]
            )

            sensor_counts.update(
                decode(x) for x in radar["sensor"]
            )

            # Decode the object class C from the CMTO convention.
            labels = radar["label_id"].astype(np.int64)
            valid = np.abs(labels) > 2
            absolute = np.abs(labels)

            classes = (absolute // 1000) % 10

            for class_id in classes[valid]:
                class_counts[int(class_id)] += 1

            uncertain_count += int(np.sum(labels < -2))

            if "group" in radar.dtype.names:
                group_count += int(np.sum(radar["group"]))

            valid_instances = radar["instance_id"]
            instance_counts[file_path.name] = len(
                np.unique(valid_instances[valid_instances > 0])
            )

            file_details.append(
                (
                    file_path.name,
                    n,
                    len(frames),
                    int(frames.min()) if len(frames) else -1,
                    int(frames.max()) if len(frames) else -1,
                )
            )

    return {
        "files": len(files),
        "detections": total_detections,
        "frames": total_frames,
        "labels": label_counts,
        "readable": readable_counts,
        "sensors": sensor_counts,
        "classes": class_counts,
        "uncertain": uncertain_count,
        "groups": group_count,
        "instances": instance_counts,
        "details": file_details,
    }


def main():

    if not ROOT.exists():
        raise FileNotFoundError(ROOT)

    report = []

    def write(message=""):
        print(message)
        report.append(str(message))

    write("=" * 75)
    write("RADAR GHOST DATASET - COMPLETE LABEL AUDIT")
    write("=" * 75)
    write(f"Dataset: {ROOT}")

    results = {}

    for split in SPLITS:

        write("\n" + "=" * 75)
        write(f"SPLIT: {split.upper()}")
        write("=" * 75)

        result = audit_split(split)
        results[split] = result

        write(f"HDF5 files: {result['files']}")
        write(f"Radar detections: {result['detections']:,}")
        write(f"Total frames across recordings: {result['frames']:,}")

        write("\nRADAR SENSOR DISTRIBUTION")
        for key, count in sorted(result["sensors"].items()):
            write(f"  {key}: {count:,}")

        write("\nLABEL ID DISTRIBUTION")
        for key, count in sorted(result["labels"].items()):
            write(f"  {key}: {count:,}")

        write("\nHUMAN-READABLE LABEL DISTRIBUTION")
        for key, count in result["readable"].most_common():
            write(f"  {key}: {count:,}")

        write("\nOBJECT CLASS DISTRIBUTION (C digit)")
        for key, count in sorted(result["classes"].items()):
            write(f"  class {key}: {count:,}")

        write(f"\nUncertain/sketchy annotations: {result['uncertain']:,}")
        write(f"Group annotations: {result['groups']:,}")

        write("\nRECORDING DETAILS")
        for name, detections, frames, first, last in result["details"]:
            write(
                f"  {name}: detections={detections:,}, "
                f"frames={frames:,}, frame range={first}-{last}"
            )

    write("\n" + "=" * 75)
    write("COMBINED DATASET SUMMARY")
    write("=" * 75)

    for split in SPLITS:
        r = results[split]
        write(
            f"{split}: {r['files']} files, "
            f"{r['detections']:,} detections, "
            f"{r['frames']:,} frames"
        )

    write("\nAudit completed.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"\nReport saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
