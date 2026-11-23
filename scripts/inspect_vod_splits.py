from pathlib import Path

DATASET_ROOT = Path(
    "~/Downloads/view_of_delft_PUBLIC(4)/radar_5frames"
).expanduser()

print("\n========== DATASET SPLIT INSPECTION ==========")

for split in ["train", "val", "test"]:

    split_file = DATASET_ROOT / "ImageSets" / f"{split}.txt"

    if not split_file.exists():
        print(f"\n{split}: SPLIT FILE MISSING")
        continue

    frame_ids = [
        line.strip()
        for line in split_file.read_text().splitlines()
        if line.strip()
    ]

    print(f"\n{split.upper()} SPLIT")
    print("-" * 40)
    print("Number of frame IDs:", len(frame_ids))

    # Check where the radar files are located.
    training_radar = DATASET_ROOT / "training" / "velodyne"
    testing_radar = DATASET_ROOT / "testing" / "velodyne"

    in_training = sum(
        (training_radar / f"{frame_id}.bin").exists()
        for frame_id in frame_ids
    )

    in_testing = sum(
        (testing_radar / f"{frame_id}.bin").exists()
        for frame_id in frame_ids
    )

    print("Radar files in training:", in_training)
    print("Radar files in testing:", in_testing)

    # Check annotations in the training folder.
    label_dir = DATASET_ROOT / "training" / "label_3"

    labels_found = sum(
        (label_dir / f"{frame_id}.txt").exists()
        for frame_id in frame_ids
    )

    print("Annotations in training:", labels_found)


print("\n========== PRECOMPUTED INFO FILES ==========")

for file in DATASET_ROOT.glob("*.pkl"):
    print(f"{file.name:30s} {file.stat().st_size / (1024**2):.2f} MB")
