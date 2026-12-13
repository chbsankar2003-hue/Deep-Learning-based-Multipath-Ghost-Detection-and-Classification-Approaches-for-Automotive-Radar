"""
Mirror (specular multipath) geometry for ONE flat reflector.   -> put in src/geometry/mirror.py

Conventions: 2-D, sensor S at `sensor` (default origin), wall = line through p0 with unit normal n.
Velocity sign: positive radial velocity = path length increasing (moving away).
Formulas follow Kopp et al. (ITSC 2021) as summarised in the study guide, Section 3.
"""
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def mirror_point(x, p0, n):
    """x' = x - 2((x - p0).n) n   (works for one point or an [N,2] array)."""
    x, p0, n = np.asarray(x, float), np.asarray(p0, float), unit(n)
    return x - 2.0 * np.sum((x - p0) * n, axis=-1, keepdims=True) * n


def ghost_candidates(o, p0, n, sensor=(0.0, 0.0), v_o=None):
    """
    Where do the ghosts of object point `o` appear for this wall?
    Returns None if the geometry is impossible (object and sensor on different sides of the wall,
    or the reflection point would lie behind the sensor).
    Keys: o_mirror, reflection_point, d_11, d_12_22, d_23, az_o, az_r, and (if v_o given) v_11, v_23, v_2nd.
    Ranges are 'half path length' (what the radar reports); azimuths in radians from the +x axis.
    """
    o, p0, n, s = (np.asarray(a, float) for a in (o, p0, n, sensor))
    n = unit(n)
    d_o, d_s = np.dot(o - p0, n), np.dot(s - p0, n)
    if d_o * d_s <= 0:                       # not on the same side -> no specular path
        return None
    o_m = mirror_point(o, p0, n)
    denom = np.dot(o_m - s, n)
    t = np.dot(p0 - s, n) / denom            # line S->O' meets the wall at s + t(o_m - s)
    if not (0.0 < t < 1.0):
        return None
    r_pt = s + t * (o_m - s)
    r, d_or, d_11 = np.linalg.norm(r_pt - s), np.linalg.norm(o - r_pt), np.linalg.norm(o - s)
    out = {
        "o_mirror": o_m, "reflection_point": r_pt,
        "d_11": d_11,                         # real detection
        "d_23": r + d_or,                     # type-2, 3rd order  (= |o_mirror - s|)
        "d_12_22": 0.5 * (d_11 + r + d_or),   # 2nd-order ghosts (type-1 and type-2)
        "az_o": float(np.arctan2(*(o - s)[::-1])),
        "az_r": float(np.arctan2(*(r_pt - s)[::-1])),
    }
    if v_o is not None:                       # stationary sensor
        v_o = np.asarray(v_o, float)
        out["v_11"] = float(np.dot(v_o, unit(o - s)))
        out["v_23"] = float(np.dot(v_o, unit(o - r_pt)))
        out["v_2nd"] = 0.5 * (out["v_11"] + out["v_23"])
    return out


def position_from_range_az(rng, az, sensor=(0.0, 0.0)):
    return np.asarray(sensor, float) + rng * np.array([np.cos(az), np.sin(az)])


def match_tolerance(rng, az_res_deg=1.8, rng_res=0.15, k=2.0):
    """Lateral + radial uncertainty (metres) of a detection at range `rng`; grows with range."""
    return k * np.hypot(rng * np.radians(az_res_deg), rng_res)
