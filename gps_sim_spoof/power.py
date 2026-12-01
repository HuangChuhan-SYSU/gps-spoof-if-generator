"""Per-satellite spoof power advantage in dB, relative to that satellite."""

import numpy as np


PRESETS = {
    "match": {"t2_start_db": 0.0, "t2_end_db": 0.0, "t3_end_db": 0.0, "curve": "constant"},
    "weak_then_3db": {"t2_start_db": -6.0, "t2_end_db": 0.0, "t3_end_db": 3.0, "curve": "smoothstep"},
    "weak_then_6db": {"t2_start_db": -6.0, "t2_end_db": 0.0, "t3_end_db": 6.0, "curve": "smoothstep"},
    "weak_then_10db": {"t2_start_db": -6.0, "t2_end_db": 0.0, "t3_end_db": 10.0, "curve": "smoothstep"},
    "always_high": {"t2_start_db": 6.0, "t2_end_db": 6.0, "t3_end_db": 6.0, "curve": "constant"},
}


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _blend(start_db, end_db, curve, fraction):
    if curve == "constant":
        return float(end_db)
    if curve == "linear":
        weight = float(np.clip(fraction, 0.0, 1.0))
    elif curve == "smoothstep":
        weight = float(smoothstep(fraction))
    else:
        raise ValueError(f"未知的功率曲线: {curve}")
    return float(start_db + (end_db - start_db) * weight)


def normalize_power(spec):
    spec = dict(spec or {})
    preset = spec.get("preset", "weak_then_6db")
    if preset not in PRESETS:
        raise ValueError(f"未知的功率预设: {preset}")
    base = dict(PRESETS[preset])
    for key in ("t2_start_db", "t2_end_db", "t3_end_db", "curve"):
        if spec.get(key) is not None:
            base[key] = spec[key]
    base["curve"] = str(base["curve"]).lower()
    base["waypoints"] = spec.get("waypoints")
    base["per_prn"] = {str(k): v for k, v in dict(spec.get("per_prn") or {}).items()}
    if base["curve"] not in ("constant", "linear", "smoothstep", "waypoints"):
        raise ValueError(f"未知的功率曲线: {base['curve']}")
    return base


def _waypoints(file_t, waypoints):
    if not waypoints:
        raise ValueError("waypoints 功率曲线需要 (时间, dB) 节点")
    nodes = sorted((float(t), float(db)) for t, db in waypoints)
    if file_t <= nodes[0][0]:
        return nodes[0][1]
    if file_t >= nodes[-1][0]:
        return nodes[-1][1]
    for (t0, y0), (t1, y1) in zip(nodes, nodes[1:]):
        if t0 <= file_t <= t1:
            return y0 + (y1 - y0) * (file_t - t0) / max(t1 - t0, 1e-12)
    return nodes[-1][1]


def advantage_db(file_t, edges, power, prn=None):
    """Return the commanded spoof advantage at one file time.

    ``edges`` is ``(t_T2, t_T3, t_T4)`` in seconds from the first sample.
    Amplitude is forced to zero before T2 by the sampler; this function still
    reports the curve value so the truth file can show the command.
    """
    local = power
    if prn is not None and str(int(prn)) in power["per_prn"]:
        local = normalize_power({**power, **power["per_prn"][str(int(prn))]})
    if local["curve"] == "waypoints":
        return _waypoints(file_t, local["waypoints"])
    t2, t3, t4 = edges
    if file_t < t2:
        return float(local["t2_start_db"])
    if file_t < t3:
        return _blend(local["t2_start_db"], local["t2_end_db"], local["curve"], (file_t - t2) / max(t3 - t2, 1e-12))
    if file_t < t4:
        return _blend(local["t2_end_db"], local["t3_end_db"], local["curve"], (file_t - t3) / max(t4 - t3, 1e-12))
    return float(local["t3_end_db"])


def amplitude_ratio(advantage_db_value):
    return 10.0 ** (float(advantage_db_value) / 20.0)


def elevation_amplitude(elevation_rad):
    """Authentic amplitude relative to a zenith satellite. Low elevation is weaker."""
    sine = np.sin(np.clip(elevation_rad, np.deg2rad(5.0), np.pi / 2.0))
    return float(np.sqrt(sine))
