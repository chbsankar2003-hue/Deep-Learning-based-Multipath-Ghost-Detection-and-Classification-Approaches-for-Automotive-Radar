import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph


def main():

    dataset = RadarGhostDataset(split="train")

    # Use one complete frame.
    sample = dataset[0]

    features = sample["features"]

    edge_index, edge_attr = build_radius_knn_graph(
        features,
        k=16,
        radius=4.0
    )

    print("\nGRAPH CONSTRUCTION TEST")
    print("-" * 50)

    print("Sequence:", sample["sequence"])
    print("Frame:", sample["frame_id"])

    print("Number of radar points:", features.shape[0])
    print("Number of graph nodes:", features.shape[0])

    print("Number of graph edges:", edge_index.shape[1])

    print("Edge index shape:", tuple(edge_index.shape))
    print("Edge attributes shape:", tuple(edge_attr.shape))

    if edge_index.shape[1] > 0:

        print("\nFirst five edges:")
        print(edge_index[:, :5])

        print("\nFirst five edge attributes:")
        print(edge_attr[:5])

        print(
            "\nMaximum edge distance:",
            edge_attr[:, 4].max().item()
        )

        print(
            "Minimum edge distance:",
            edge_attr[:, 4].min().item()
        )

    print("\nGraph construction test completed.")


if __name__ == "__main__":
    main()
