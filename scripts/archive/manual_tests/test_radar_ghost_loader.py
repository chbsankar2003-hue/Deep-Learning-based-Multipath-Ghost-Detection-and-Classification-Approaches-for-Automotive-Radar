import numpy as np
import torch

from torch.utils.data import DataLoader

from src.datasets.radar_ghost_dataset import RadarGhostDataset


def main():

    print("=" * 70)
    print("TESTING RADAR GHOST DATASET LOADER")
    print("=" * 70)

    train_dataset = RadarGhostDataset(split="train")
    val_dataset = RadarGhostDataset(split="val")
    test_dataset = RadarGhostDataset(split="test")

    print("\nDATASET SIZES")
    print("Train frames:", len(train_dataset))
    print("Validation frames:", len(val_dataset))
    print("Test frames:", len(test_dataset))

    print("\nINSPECTING FIRST TRAINING FRAMES")

    for i in range(min(5, len(train_dataset))):

        sample = train_dataset[i]

        x = sample["features"]
        labels = sample["labels"]["target_label"]

        print("\n" + "-" * 60)
        print("Sequence:", sample["sequence"])
        print("Frame:", sample["frame_id"])
        print("Radar feature shape:", tuple(x.shape))
        print("Feature columns: x, y, radial velocity, amplitude")
        print("Number of points:", len(x))

        print("Real-object points:",
              int((labels == 1).sum()))

        print("Ghost points:",
              int((labels == 2).sum()))

        print("Background points:",
              int((labels == 0).sum()))

        print("Ignored/uncertain points:",
              int((labels == -1).sum()))

        print("Unique instance IDs:",
              len(torch.unique(sample["instance_ids"])))

        print("Sensors:",
              np.unique(sample["sensor"], return_counts=True))

        print("Mirror descriptions:",
              np.unique(sample["mirror"])[:10])

        print("Feature minimum:",
              x.min(dim=0).values.tolist())

        print("Feature maximum:",
              x.max(dim=0).values.tolist())

    print("\nTESTING VARIABLE-SIZE BATCH LOADING")

    # Different frames contain different numbers of points.
    # Therefore, we keep samples as a list instead of stacking
    # them into one fixed-size tensor.
    loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: batch
    )

    batch = next(iter(loader))

    print("Number of frames in batch:", len(batch))

    for i, sample in enumerate(batch):
        print(
            f"Batch item {i}: "
            f"{sample['sequence']} "
            f"frame={sample['frame_id']} "
            f"points={len(sample['features'])}"
        )

    print("\nALL LOADER TESTS COMPLETED.")


if __name__ == "__main__":
    main()
