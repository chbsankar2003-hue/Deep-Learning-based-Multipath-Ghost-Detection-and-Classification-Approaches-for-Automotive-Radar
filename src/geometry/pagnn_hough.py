"""Hough-based extraction of candidate flat reflectors from stationary radar points."""
import numpy as np


def _fit_tls(points):
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    direction = vt[0]
    direction /= np.linalg.norm(direction) + 1e-12
    normal = np.array([-direction[1], direction[0]])
    return centre, direction, normal


def extract_reflectors_hough(
    points_xy,
    radial_velocity,
    velocity_threshold=0.05,
    rho_resolution=0.15,
    distance_threshold=0.30,
    min_inliers=8,
    min_length=2.0,
    max_reflectors=8,
    theta_bins=180,
):
    """
    Detect candidate line reflectors using a Hough accumulator.

    Returns line segments with p0, p1, centre, normal, direction and extent.
    These are geometric candidates, not independently verified physical walls.
    """
    points = np.asarray(points_xy, dtype=np.float64)
    velocity = np.asarray(radial_velocity, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must have shape [N,2]")
    if len(points) != len(velocity):
        raise ValueError("points and velocity lengths differ")

    valid = np.isfinite(points).all(axis=1) & np.isfinite(velocity)
    points = points[valid & (np.abs(velocity) <= velocity_threshold)]

    if len(points) < min_inliers:
        return []

    remaining = points.copy()
    theta = np.linspace(-np.pi / 2, np.pi / 2, theta_bins, endpoint=False)
    c, s = np.cos(theta), np.sin(theta)
    max_rho = np.max(np.abs(remaining)) * np.sqrt(2) + 1.0
    rho_values = np.arange(-max_rho, max_rho + rho_resolution, rho_resolution)
    reflectors = []

    for _ in range(max_reflectors):
        if len(remaining) < min_inliers:
            break

        accumulator = np.zeros((len(rho_values), theta_bins), dtype=np.int32)
        for ti in range(theta_bins):
            rho = remaining[:, 0] * c[ti] + remaining[:, 1] * s[ti]
            bins = np.rint((rho - rho_values[0]) / rho_resolution).astype(int)
            bins = bins[(bins >= 0) & (bins < len(rho_values))]
            np.add.at(accumulator[:, ti], bins, 1)

        ri, ti = np.unravel_index(np.argmax(accumulator), accumulator.shape)
        if accumulator[ri, ti] < min_inliers:
            break

        normal0 = np.array([c[ti], s[ti]])
        rho0 = rho_values[ri]
        inliers = np.abs(remaining @ normal0 - rho0) <= distance_threshold

        if inliers.sum() < min_inliers:
            break

        centre, direction, normal = _fit_tls(remaining[inliers])
        residual = np.abs((remaining - centre) @ normal)
        refined = residual <= distance_threshold
        pts = remaining[refined]

        if len(pts) >= min_inliers:
            centre, direction, normal = _fit_tls(pts)
            t = (pts - centre) @ direction
            t_min, t_max = float(t.min()), float(t.max())

            if t_max - t_min >= min_length:
                reflectors.append({
                    "p0": centre + t_min * direction,
                    "p1": centre + t_max * direction,
                    "centre": centre,
                    "normal": normal,
                    "direction": direction,
                    "t_min": t_min,
                    "t_max": t_max,
                    "length": t_max - t_min,
                    "num_inliers": int(len(pts)),
                })

        # Remove the detected line's inliers before detecting another line.
        remaining = remaining[~refined]

    return reflectors


def point_segment_distance(point, p0, p1):
    point, p0, p1 = map(lambda x: np.asarray(x, dtype=float), (point, p0, p1))
    d = p1 - p0
    denom = float(d @ d)
    if denom < 1e-12:
        return float(np.linalg.norm(point - p0))
    t = np.clip(((point - p0) @ d) / denom, 0.0, 1.0)
    return float(np.linalg.norm(point - (p0 + t * d)))


def mirror_across_line(point, reflector):
    point = np.asarray(point, dtype=float)
    p0 = reflector["centre"]
    normal = reflector["normal"]
    return point - 2.0 * np.dot(point - p0, normal) * normal


def reflection_point(sensor, mirrored_point, reflector):
    """Intersection of sensor-to-mirrored-object ray with reflector line."""
    sensor = np.asarray(sensor, dtype=float)
    mirrored_point = np.asarray(mirrored_point, dtype=float)
    p0 = reflector["p0"]
    p1 = reflector["p1"]

    ray = mirrored_point - sensor
    wall = p1 - p0
    denom = ray[0] * wall[1] - ray[1] * wall[0]
    if abs(denom) < 1e-10:
        return None

    delta = p0 - sensor
    t = (delta[0] * wall[1] - delta[1] * wall[0]) / denom
    u = (delta[0] * ray[1] - delta[1] * ray[0]) / denom

    if not (0.0 < t < 1.0 and 0.0 <= u <= 1.0):
        return None
    return sensor + t * ray


def ray_is_occluded(sensor, target, reflectors):
    """
    Geometric line-of-sight indicator.

    This is an explicitly documented approximation for the object occlusion
    feature; it is not claimed to reproduce the paper's exact s_occ equation.
    """
    sensor = np.asarray(sensor, dtype=float)
    target = np.asarray(target, dtype=float)
    ray = target - sensor
    ray_length = np.linalg.norm(ray)
    if ray_length < 1e-9:
        return False

    for wall in reflectors:
        hit = reflection_point(sensor, target, wall)
        if hit is not None and np.linalg.norm(hit - sensor) < ray_length - 1e-3:
            return True
    return False
