import torch

from src.datasets.vod_radar_dataset import VoDRadarDataset


DATASET_ROOT = (
    "~/Downloads/view_of_delft_PUBLIC(4)/radar_5frames"
)

# Expand the home-directory symbol.
from pathlib import Path
DATASET_ROOT = Path(DATASET_ROOT).expanduser()


# Load training split.
dataset = VoDRadarDataset(
    dataset_root=DATASET_ROOT,
    split="train"
)

print("\n========== DATASET SUMMARY ==========")

print("Number of training frames:", len(dataset))


# Load the first sample.
sample = dataset[0]

print("\n========== FIRST SAMPLE ==========")

print("Frame ID:", sample["frame_id"])

print("Radar tensor shape:", sample["points"].shape)

print("Radar tensor type:", sample["points"].dtype)

print("Number of annotated objects:", len(sample["annotations"]))

print("Available pose transformations:", list(sample["poses"].keys()))


# Check the radar tensor.
points = sample["points"]

print("\n========== RADAR TENSOR CHECK ==========")

print("First five radar points:")
print(points[:5])

print("Minimum values:", torch.min(points, dim=0).values)

print("Maximum values:", torch.max(points, dim=0).values)


# Load another sample.
second_sample = dataset[1]

print("\n========== SECOND SAMPLE ==========")

print("Frame ID:", second_sample["frame_id"])

print("Radar tensor shape:", second_sample["points"].shape)

print("Number of annotations:", len(second_sample["annotations"]))

print("\nDATASET LOADER TEST COMPLETED.")
