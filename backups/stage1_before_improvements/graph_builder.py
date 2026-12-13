import numpy as np
import torch

try:
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def build_radius_knn_graph(features, k=16, radius=4.0):

    """
    Directed radius-truncated k-nearest-neighbour graph.

    Each radar detection is a node.

    An edge connects a point to one of its nearest neighbours
    if their spatial distance is <= radius.

    Input:
        features [N, 4]:
        x, y, radial velocity, amplitude

    Output:
        edge_index [2, E]
        edge_attr  [E, 5]
    """

    if features.ndim != 2 or features.shape[1] != 4:
        raise ValueError("Expected features with shape [N, 4]")

    if k <= 0 or radius <= 0:
        raise ValueError("k and radius must be positive")

    if not torch.isfinite(features).all():
        raise ValueError("Features contain NaN or Inf")

    n = features.shape[0]
    device = features.device

    if n < 2:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, 5), dtype=features.dtype, device=device)
        )

    xy = features[:, :2].detach().cpu().numpy()

    source_list = []
    destination_list = []

    if SCIPY_AVAILABLE:

        tree = cKDTree(xy)

        neighbour_count = min(k + 1, n)

        distances, indices = tree.query(
            xy,
            k=neighbour_count,
            distance_upper_bound=radius
        )

        if neighbour_count == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        for destination in range(n):

            for distance, source in zip(
                distances[destination],
                indices[destination]
            ):

                if not np.isfinite(distance):
                    continue

                if source >= n or source == destination:
                    continue

                source_list.append(int(source))
                destination_list.append(destination)

    else:

        distances = torch.cdist(
            features[:, :2],
            features[:, :2]
        )

        distances.fill_diagonal_(float("inf"))
        distances[distances > radius] = float("inf")

        neighbour_count = min(k, n - 1)

        nearest_distances, nearest_indices = torch.topk(
            distances,
            k=neighbour_count,
            dim=1,
            largest=False
        )

        valid = torch.isfinite(nearest_distances)

        destinations = torch.arange(
            n,
            device=device
        ).unsqueeze(1).expand_as(nearest_indices)

        source_list = nearest_indices[valid].tolist()
        destination_list = destinations[valid].tolist()

    if not source_list:

        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, 5), dtype=features.dtype, device=device)
        )

    source = torch.tensor(
        source_list,
        dtype=torch.long,
        device=device
    )

    destination = torch.tensor(
        destination_list,
        dtype=torch.long,
        device=device
    )

    edge_index = torch.stack(
        [source, destination],
        dim=0
    )

    difference = features[source] - features[destination]

    edge_distance = torch.norm(
        difference[:, :2],
        dim=1,
        keepdim=True
    )

    edge_attr = torch.cat(
        [difference, edge_distance],
        dim=1
    )

    return edge_index, edge_attr
