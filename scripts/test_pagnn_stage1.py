import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import (
    PAGNNStage1,
    normalize_radar_features
)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = RadarGhostDataset(split="train")
    sample = dataset[0]

    raw_features = sample["features"].to(device)

    # Build spatial neighbours using physical x/y coordinates in metres.
    edge_index, edge_attr = build_radius_knn_graph(
        raw_features,
        k=16,
        radius=4.0
    )

    # Normalize features only after constructing the physical-space graph.
    features = normalize_radar_features(raw_features)

    model = PAGNNStage1(
        input_dim=4,
        hidden_dim=64
    ).to(device)

    outputs = model(
        features,
        edge_index
    )

    print("\nPAGNN STAGE 1 TEST")
    print("-" * 60)

    print("Sequence:", sample["sequence"])
    print("Frame:", sample["frame_id"])

    print("Input feature shape:", tuple(features.shape))
    print("Graph edge shape:", tuple(edge_index.shape))
    print("Edge attribute shape:", tuple(edge_attr.shape))

    print(
        "Point embedding shape:",
        tuple(outputs["point_embeddings"].shape)
    )

    print(
        "Target logits shape:",
        tuple(outputs["target_logits"].shape)
    )

    print(
        "Affinity logits shape:",
        tuple(outputs["affinity_logits"].shape)
    )

    for key, value in outputs.items():

        if not torch.isfinite(value).all():
            raise RuntimeError(f"Non-finite values in {key}")

    print("\nAll network outputs are finite.")
    print("PAGNN Stage 1 forward pass successful.")


if __name__ == "__main__":
    main()
