from pathlib import Path
from collections import Counter
from src.datasets.radar_ghost_dataset import RadarGhostDataset

ROOT = str(Path.home() / "Datasets/RadarGhostDataset/original")

for split in ["train", "val", "test"]:
    print(f"\n========== {split.upper()} ==========")

    dataset = RadarGhostDataset(
        root=ROOT,
        split=split
    )

    counts = Counter()

    for i in range(len(dataset)):
        sample = dataset[i]
        targets = sample["labels"]["stage1_target"]

        counts.update(targets.tolist())

    total = sum(counts.values())

    for label, name in [
        (-1, "Ignored"),
        (0, "Negative (background + real objects)"),
        (1, "Positive (ghosts)")
    ]:
        count = counts[label]
        print(f"{name}: {count:,} ({100*count/max(total,1):.4f}%)")

    print("Total:", f"{total:,}")
