"""Paper-aligned radar point filtering shared by PAGNN training and inference."""
import numpy as np
from src.geometry.pagnn_hough import (
    extract_reflectors_hough,
    point_segment_distance,
)

def preprocess_radar_points(raw, velocity_threshold=0.05,
                            reflector_distance=0.30):
    """
    Detect candidate reflectors from low-Doppler points, then remove:
      1. points with |radial velocity| <= 0.05 m/s;
      2. points within 0.30 m of an extracted reflector.

    Returns filtered points, original point indices, and reflector candidates.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 4:
        raise ValueError(f"Expected radar features [N,4+], got {raw.shape}")

    valid = np.isfinite(raw[:, :4]).all(axis=1)
    reflectors = extract_reflectors_hough(
        raw[valid, :2], raw[valid, 2],
        velocity_threshold=velocity_threshold,
    )

    keep = valid & (np.abs(raw[:, 2]) > velocity_threshold)

    for wall in reflectors:
        distances = np.array([
            point_segment_distance(p, wall["p0"], wall["p1"])
            for p in raw[:, :2]
        ])
        keep &= distances > reflector_distance

    indices = np.flatnonzero(keep)
    return raw[indices], indices, reflectors


def prepare_pagnn_frame(raw, velocity_threshold=0.05,
                        reflector_distance=0.30):
    """Prepare a radar frame and preserve original point indices."""
    return preprocess_radar_points(
        raw,
        velocity_threshold=velocity_threshold,
        reflector_distance=reflector_distance,
    )
