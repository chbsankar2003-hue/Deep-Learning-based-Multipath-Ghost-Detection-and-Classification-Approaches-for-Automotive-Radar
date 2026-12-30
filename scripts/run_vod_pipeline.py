import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pathlib import Path
from collections import Counter
import csv
import json
import time

import numpy as np

from src.datasets.vod_temporal_dataset import VoDTemporalDataset
from src.geometry.vod_pipeline import (
    read_calibration,
    transform_points,
    parse_annotations,
    associate_objects,
    extract_persistent_lines,
)

BASE = Path.home() / "Datasets/View-of-Delft/view_of_delft_PUBLIC(4)"
ROOT = BASE / "radar_5frames"
OUT = Path("outputs/vod/current_scan_only")
OUT.mkdir(parents=True, exist_ok=True)


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return

    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


overall = {}
all_object_rows = []
all_line_rows = []

print("=" * 90)
print("VIEW-OF-DELFT RADAR PIPELINE")
print("Full train and validation splits; test split is not accessed.")
print("=" * 90)

for split in ("train", "val"):
    print(f"\n========== {split.upper()} ==========")

    ds = VoDTemporalDataset(
        ROOT,
        split=split,
        leakage_safe=True,
    )

    start = time.time()

    frames = 0
    radar_points = 0
    retained_points = 0
    removed_points = 0
    missing_calibration = 0
    annotation_count = 0
    supported_objects = 0
    object_class_counts = Counter()
    object_supported_counts = Counter()
    static_point_count = 0
    line_count = 0
    persistent_line_count = 0
    line_offset_counts = Counter()
    frame_errors = []

    for i in range(len(ds)):
        sample = ds[i]
        fid = sample["frame_id"]
        points = sample["points"].numpy()

        frames += 1
        radar_points += sample["filter_stats"]["original"]
        retained_points += sample["filter_stats"]["retained"]
        removed_points += sample["filter_stats"]["removed"]

        calib_path = (
            ROOT / "training/calib" / f"{fid}.txt"
        )

        if not calib_path.exists():
            missing_calibration += 1
            frame_errors.append({
                "frame_id": fid,
                "error": "missing calibration",
            })
            continue

        try:
            T = read_calibration(calib_path)
            camera_xyz = transform_points(points, T)

            annotations = parse_annotations(
                ROOT / "training/label_3" / f"{fid}.txt"
            )

            object_rows = associate_objects(
                points,
                camera_xyz,
                annotations,
            )

            for row in object_rows:
                row["frame_id"] = fid
                all_object_rows.append(row)

                annotation_count += 1
                supported_objects += row["supported"]
                object_class_counts[row["class"]] += 1
                object_supported_counts[row["class"]] += (
                    row["supported"]
                )

            candidates, lines = extract_persistent_lines(points)

            static_point_count += len(candidates)
            line_count += len(lines)

            for line in lines:
                persistent_line_count += int(line["persistent"])
                for offset in line["supporting_offsets"]:
                    line_offset_counts[int(offset)] += 1

                all_line_rows.append({
                    "frame_id": fid,
                    "offset": line["offset"],
                    "num_points": line["num_points"],
                    "center_x": line["center_xy"][0],
                    "center_y": line["center_xy"][1],
                    "direction_x": line["direction_xy"][0],
                    "direction_y": line["direction_xy"][1],
                    "length_m": line["length_m"],
                    "median_residual_m": line["median_residual_m"],
                    "mean_rcs": line["mean_rcs"],
                    "mean_compensated_velocity":
                        line["mean_compensated_velocity"],
                    "supporting_offsets": ";".join(
                        map(str, line["supporting_offsets"])
                    ),
                    "num_supporting_scans":
                        line["num_supporting_scans"],
                    "persistent": int(line["persistent"]),
                })

        except Exception as exc:
            frame_errors.append({
                "frame_id": fid,
                "error": repr(exc),
            })

        if (i + 1) % 500 == 0 or i + 1 == len(ds):
            print(
                f"{split}: processed {i + 1}/{len(ds)} frames | "
                f"objects={annotation_count} | "
                f"static points={static_point_count} | "
                f"lines={line_count}"
            )

    elapsed = time.time() - start

    class_summary = {}
    for cls in sorted(object_class_counts):
        total = object_class_counts[cls]
        supported = object_supported_counts[cls]
        class_summary[cls] = {
            "objects": total,
            "objects_with_radar_support": supported,
            "support_rate": supported / total if total else 0.0,
        }

    overall[split] = {
        "frames_in_split": len(ds),
        "temporal_scan_provenance_verified": False,
        "temporal_split_filter_applied": False,
        "leakage_protection_mode": "current_scan_only_no_history",
        "cross_split_history_leakage_prevented_conservatively": True,
        "temporal_history_used": False,
        "frames_processed": frames,
        "radar_points_before_filter": radar_points,
        "radar_points_after_filter": retained_points,
        "temporal_points_removed_by_filter": removed_points,
        "missing_calibration_files": missing_calibration,
        "annotation_objects": annotation_count,
        "objects_with_radar_support": supported_objects,
        "object_support_rate": (
            supported_objects / annotation_count
            if annotation_count else 0.0
        ),
        "object_classes": class_summary,
        "static_strong_candidate_points": static_point_count,
        "linear_reflector_candidates": line_count,
        "persistent_linear_candidates": persistent_line_count,
        "line_support_by_temporal_offset": dict(line_offset_counts),
        "processing_seconds": elapsed,
        "frames_per_second": frames / elapsed if elapsed else 0.0,
        "frame_errors": frame_errors[:100],
        "total_frame_errors": len(frame_errors),
    }

    print("\nSPLIT SUMMARY")
    print(json.dumps(overall[split], indent=2))

write_csv(OUT / "vod_object_associations.csv", all_object_rows)
write_csv(OUT / "vod_reflector_line_candidates.csv", all_line_rows)

summary_path = OUT / "vod_full_pipeline_summary.json"
summary_path.write_text(json.dumps(overall, indent=2))

print("\n" + "=" * 90)
print("VO-D PIPELINE COMPLETE")
print("=" * 90)
print("Object records:", len(all_object_rows))
print("Reflector line records:", len(all_line_rows))
print("Summary:", summary_path)
print("Object CSV:", OUT / "vod_object_associations.csv")
print("Reflector CSV:", OUT / "vod_reflector_line_candidates.csv")
