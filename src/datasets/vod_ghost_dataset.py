"""VoD 3+1D radar frames for PAGNN: current scan, ego-motion-compensated Doppler, urban reflectors, ghost labels.

ONLY read_multipath_labels() depends on the supervisor's annotation format. Adapt that one function when the files
arrive. Until then real/background labels work and ghost labels are missing (an error is raised for training).
"""
from pathlib import Path

import numpy as np

from src.datasets.vod_temporal_dataset import VoDTemporalDataset
from src.geometry.pagnn_hough import point_segment_distance
from src.geometry.vod_pipeline import parse_annotations, points_in_kitti_box, read_calibration, transform_points
from src.geometry.vod_urban_reflectors import extract_urban_reflectors

ROAD_USERS = {"Car", "Pedestrian", "Cyclist", "rider", "moped_scooter", "motor", "truck", "vehicle_other", "ride_other", "ride_uncertain"}
SENSOR = (0.0, 0.0)                 # VoD points are already in the radar frame
MOVING_V, WALL_DISTANCE = 0.5, 0.3  # m/s on compensated Doppler; metres


def read_multipath_labels(label_dir, split, frame_id, n_points):
    """Expected: <label_dir>/<split>/<frame>.npz or <label_dir>/<frame>.npz, arrays in the ORDER OF THE radar_5frames .bin:
    ghost [N] (0/1), optional code [N] (type*10 + order) and track [N] (id of the source object)."""
    path = next((p for p in (Path(label_dir) / split / f"{frame_id}.npz", Path(label_dir) / f"{frame_id}.npz") if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"No multipath labels for frame {frame_id} in {label_dir}")
    d = np.load(path)
    ghost = np.asarray(d["ghost"]).astype(bool)
    if len(ghost) != n_points:
        raise ValueError(f"{path}: {len(ghost)} labels for {n_points} radar points - wrong point order or wrong radar folder")
    code = np.asarray(d["code"]).astype(np.int64) if "code" in d else np.full(n_points, -1)
    track = np.asarray(d["track"]).astype(np.int64) if "track" in d else np.zeros(n_points, np.int64)
    return ghost, code, track


class VoDGhostDataset:
    """dataset[i] -> dict(raw [M,5] = x, y, z, compensated v, RCS of moving current-scan points; label, instance, code, walls)."""

    def __init__(self, root, split, label_dir=None):
        self.base, self.split, self.label_dir = VoDTemporalDataset(root, split=split), split, label_dir

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        fid = self.base.frame_ids[i]
        pts = self.base.load_raw_points(fid)
        n = len(pts)
        # Reflectors: static points of all five scans (VoD already aligned them; never transform them again).
        static = (np.abs(pts[:, 5]) <= MOVING_V) & (np.linalg.norm(pts[:, :2], axis=1) < 60)
        walls = extract_urban_reflectors(pts[static, :3])
        keep = (np.rint(pts[:, 6]) == 0) & (np.abs(pts[:, 5]) > MOVING_V)
        for w in walls:
            for k in np.flatnonzero(keep):
                keep[k] = point_segment_distance(pts[k, :2], w["p0"], w["p1"]) > WALL_DISTANCE
        label, inst, code = self._labels(fid, pts, n)
        idx = np.flatnonzero(keep)
        return {"frame_id": fid, "raw": pts[idx][:, [0, 1, 2, 5, 3]].astype(np.float32), "walls": walls, "index": idx,
                "label": label[idx], "instance": inst[idx], "code": code[idx]}

    def _labels(self, fid, pts, n):
        folder = self.base.training
        cam = transform_points(pts, read_calibration(folder / "calib" / f"{fid}.txt"))
        # Objects are annotated only inside the camera view (+-32 deg, 50 m); outside it 'background' is unknown -> ignore.
        visible = (cam[:, 2] > 0) & (cam[:, 2] <= 50) & (np.abs(cam[:, 0]) <= np.tan(np.radians(32)) * np.maximum(cam[:, 2], 1e-6))
        label, inst, code = np.where(visible, 0, -1), np.zeros(n, np.int64), np.full(n, -1, np.int64)
        real = np.zeros(n, bool)
        for k, a in enumerate(parse_annotations(folder / "label_3" / f"{fid}.txt")):
            inside = points_in_kitti_box(cam, a)
            if a["class"] in ROAD_USERS:
                real |= inside; label[inside] = 1; inst[inside] = k + 1
            else:
                label[inside & ~real] = -1
        if self.label_dir is not None:
            ghost, ghost_code, track = read_multipath_labels(self.label_dir, self.split, fid, n)
            label[ghost & ~real] = 2; label[ghost & real] = -1       # contradiction between box and ghost label -> ignore
            inst[ghost] = 100000 + np.maximum(track[ghost], 0) * 100 + np.maximum(ghost_code[ghost], 0); code[ghost] = ghost_code[ghost]
        return label, inst, code
