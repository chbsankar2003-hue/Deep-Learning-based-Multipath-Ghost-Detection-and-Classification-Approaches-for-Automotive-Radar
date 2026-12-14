"""VoD radar calibration, 3D object association and reflector geometry."""

from pathlib import Path
import numpy as np


def read_calibration(path):
    data = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        try:
            data[key.strip()] = np.asarray(
                [float(x) for x in value.split()],
                dtype=np.float64,
            )
        except ValueError:
            pass

    if "Tr_velo_to_cam" not in data:
        raise KeyError(f"Tr_velo_to_cam missing in {path}")

    T = np.eye(4)
    T[:3, :] = data["Tr_velo_to_cam"].reshape(3, 4)

    if "R0_rect" in data and data["R0_rect"].size == 9:
        R = np.eye(4)
        R[:3, :3] = data["R0_rect"].reshape(3, 3)
        T = R @ T

    return T


def transform_points(points, T):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    homogeneous = np.column_stack(
        [points[:, :3], np.ones(len(points))]
    )
    return (T @ homogeneous.T).T[:, :3]


def parse_annotations(path):
    """Parse VoD tracking labels in KITTI-style format."""
    result = []

    path = Path(path)
    if not path.exists():
        return result

    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) != 16:
            continue

        try:
            result.append({
                "class": f[0],
                "track_id": int(float(f[1])),
                "occlusion": int(float(f[2])),
                "h": float(f[8]),
                "w": float(f[9]),
                "l": float(f[10]),
                "location": np.asarray(
                    [float(f[11]), float(f[12]), float(f[13])],
                    dtype=np.float64,
                ),
                "rotation_y": float(f[14]),
            })
        except (ValueError, IndexError):
            continue

    return result


def points_in_kitti_box(camera_xyz, ann):
    """
    Approximate oriented KITTI 3D-box membership.

    KITTI location is treated as the bottom-centre location.
    Dimensions are h,w,l; rotation is around camera Y.
    """
    if len(camera_xyz) == 0:
        return np.zeros(0, dtype=bool)

    h, w, length = ann["h"], ann["w"], ann["l"]
    if min(h, w, length) <= 0:
        return np.zeros(len(camera_xyz), dtype=bool)

    bottom = ann["location"]
    center = bottom.copy()
    center[1] -= h / 2.0

    delta = camera_xyz - center

    angle = ann["rotation_y"]
    c, s = np.cos(angle), np.sin(angle)

    # Inverse rotation around camera Y.
    local_x = c * delta[:, 0] - s * delta[:, 2]
    local_z = s * delta[:, 0] + c * delta[:, 2]
    local_y = delta[:, 1]

    # KITTI box convention: length along local X, width along local Z.
    return (
        (np.abs(local_x) <= length / 2.0)
        & (np.abs(local_y) <= h / 2.0)
        & (np.abs(local_z) <= w / 2.0)
    )


def associate_objects(points, camera_xyz, annotations):
    """
    Associate radar points with annotated boxes.
    Returns one record per annotated object.
    """
    records = []

    for ann in annotations:
        mask = points_in_kitti_box(camera_xyz, ann)
        selected = points[mask]

        offsets, counts = np.unique(
            np.rint(selected[:, 6]).astype(int),
            return_counts=True,
        ) if len(selected) else (np.array([], dtype=int),
                                 np.array([], dtype=int))

        record = {
            "class": ann["class"],
            "track_id": ann["track_id"],
            "occlusion": ann["occlusion"],
            "radar_points": int(len(selected)),
            "supported": int(len(selected) > 0),
            "mean_rcs": float(selected[:, 3].mean()) if len(selected) else "",
            "std_rcs": float(selected[:, 3].std()) if len(selected) else "",
            "mean_radial_velocity": (
                float(selected[:, 4].mean()) if len(selected) else ""
            ),
            "mean_compensated_velocity": (
                float(selected[:, 5].mean()) if len(selected) else ""
            ),
            "std_compensated_velocity": (
                float(selected[:, 5].std()) if len(selected) else ""
            ),
            "mean_x_camera": (
                float(camera_xyz[mask, 0].mean()) if len(selected) else ""
            ),
            "mean_y_camera": (
                float(camera_xyz[mask, 1].mean()) if len(selected) else ""
            ),
            "mean_z_camera": (
                float(camera_xyz[mask, 2].mean()) if len(selected) else ""
            ),
            "temporal_offsets": ";".join(
                f"{int(o)}:{int(n)}" for o, n in zip(offsets, counts)
            ),
            "num_temporal_scans": int(len(offsets)),
        }
        records.append(record)

    return records


# ------------------------------------------------------------
# Static-return and linear-reflector candidate extraction
# ------------------------------------------------------------

def static_candidates(points, velocity_threshold=0.5,
                      rcs_quantile=0.75):
    if len(points) == 0:
        return points.copy()

    static = points[
        np.abs(points[:, 5]) <= velocity_threshold
    ]

    if len(static) < 8:
        return static

    threshold = np.quantile(static[:, 3], rcs_quantile)
    return static[static[:, 3] >= threshold]


def fit_lines_one_scan(points, offset, max_lines=2,
                       iterations=100, threshold=0.25,
                       min_inliers=8, min_length=2.0,
                       max_length=35.0, seed=42):
    """
    Fit line candidates independently for one temporal scan.
    Long, implausible lines are rejected.
    """
    if len(points) < min_inliers:
        return []

    remaining = points.copy()
    rng = np.random.default_rng(seed + abs(int(offset)) * 101)
    output = []

    for _ in range(max_lines):
        if len(remaining) < min_inliers:
            break

        xy = remaining[:, :2]
        best = None
        best_count = 0

        for _ in range(iterations):
            ids = rng.choice(len(xy), 2, replace=False)
            p1, p2 = xy[ids]
            direction = p2 - p1
            norm = np.linalg.norm(direction)

            if norm < 1e-5:
                continue

            direction /= norm
            delta = xy - p1
            distance = np.abs(
                direction[0] * delta[:, 1]
                - direction[1] * delta[:, 0]
            )
            inliers = distance <= threshold
            count = int(inliers.sum())

            if count > best_count:
                best_count = count
                best = inliers

        if best is None or best_count < min_inliers:
            break

        selected = remaining[best]
        selected_xy = selected[:, :2]
        center = selected_xy.mean(axis=0)

        _, _, vh = np.linalg.svd(
            selected_xy - center,
            full_matrices=False,
        )
        direction = vh[0]
        projections = (selected_xy - center) @ direction
        length = float(projections.max() - projections.min())

        residual = np.abs(
            direction[0] * (selected_xy[:, 1] - center[1])
            - direction[1] * (selected_xy[:, 0] - center[0])
        )
        median_residual = float(np.median(residual))

        # Reject degenerate and extremely long lines.
        if (
            min_length <= length <= max_length
            and median_residual <= threshold
        ):
            output.append({
                "offset": int(offset),
                "num_points": int(len(selected)),
                "center_xy": center.tolist(),
                "direction_xy": direction.tolist(),
                "length_m": length,
                "median_residual_m": median_residual,
                "mean_rcs": float(selected[:, 3].mean()),
                "mean_compensated_velocity": float(
                    selected[:, 5].mean()
                ),
            })

        remaining = remaining[~best]

    return output


def line_distance(a, b):
    """Approximate perpendicular separation of two line centres."""
    da = np.asarray(a["direction_xy"])
    db = np.asarray(b["direction_xy"])
    ca = np.asarray(a["center_xy"])
    cb = np.asarray(b["center_xy"])

    if abs(float(np.dot(da, db))) < np.cos(np.deg2rad(10)):
        return np.inf

    normal = np.asarray([-da[1], da[0]])
    return float(abs(np.dot(cb - ca, normal)))


def extract_persistent_lines(points):
    """
    Fit lines separately per temporal offset, then match their
    geometry across offsets. This avoids mixing scans during fitting.
    """
    candidates = static_candidates(points)
    if len(candidates) == 0:
        return candidates, []

    all_lines = []

    offsets = np.rint(candidates[:, 6]).astype(int)

    for offset in sorted(np.unique(offsets)):
        scan_points = candidates[offsets == offset]

        lines = fit_lines_one_scan(
            scan_points,
            offset=offset,
        )
        all_lines.extend(lines)

    # Each candidate line is supported by geometrically similar
    # candidates from other temporal scans.
    for line in all_lines:
        supporting_offsets = {line["offset"]}

        for other in all_lines:
            if other["offset"] == line["offset"]:
                continue

            if line_distance(line, other) <= 1.0:
                supporting_offsets.add(other["offset"])

        line["supporting_offsets"] = sorted(supporting_offsets)
        line["num_supporting_scans"] = len(supporting_offsets)
        line["persistent"] = len(supporting_offsets) >= 2

    # Keep one representative for each matched group.
    representatives = []
    for line in all_lines:
        duplicate = False
        for kept in representatives:
            same_orientation = (
                abs(np.dot(
                    line["direction_xy"],
                    kept["direction_xy"],
                )) >= np.cos(np.deg2rad(10))
            )
            if (
                same_orientation
                and line_distance(line, kept) <= 1.0
                and line["supporting_offsets"]
                    == kept["supporting_offsets"]
            ):
                duplicate = True
                break

        if not duplicate:
            representatives.append(line)

    return candidates, representatives
