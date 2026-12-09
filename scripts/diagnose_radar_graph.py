import torch
from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph


def main():
    dataset = RadarGhostDataset(split="train")

    print("Checking selected training frames")
    print("=" * 65)

    # Check frames from different parts of the training set.
    indices = [
        0,
        1,
        10,
        100,
        len(dataset) // 2,
        len(dataset) - 1
    ]

    for index in indices:
        sample = dataset[index]
        x = sample["features"]
        labels = sample["labels"]["target_label"]

        edge_index, edge_attr = build_radius_knn_graph(
            x, k=16, radius=4.0
        )

        distances = edge_attr[:, 4]

        zero_distance_edges = int(
            (distances < 1e-6).sum()
        )

        print("\nSequence:", sample["sequence"])
        print("Frame:", sample["frame_id"])
        print("Points:", len(x))
        print("Edges:", edge_index.shape[1])

        print("Feature min:", x.min(dim=0).values.tolist())
        print("Feature max:", x.max(dim=0).values.tolist())

        print("Label counts:")
        for label in torch.unique(labels):
            print(
                f"  label {int(label)}:",
                int((labels == label).sum())
            )

        print("Zero-distance edges:", zero_distance_edges)

        if len(distances) > 0:
            print("Minimum edge distance:", distances.min().item())
            print("Maximum edge distance:", distances.max().item())


if __name__ == "__main__":
    main()
