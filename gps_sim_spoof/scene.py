"""Scenario JSON: one scene or a table of scenes."""

import copy
import json

from .constants import ALLOWED_FS, DEFAULT_FS
from .power import normalize_power
from .pull import resolve_pull


DEFAULTS = {
    "sampling_freq_hz": DEFAULT_FS,
    "elevation_mask_deg": 10.0,
    "write_clean": True,
    "write_spoof": True,
    "write_iq": True,
    "lever_arm_body_m": [0.0, 0.0, 0.0],
    "cn0_target_dbhz": 45.0,
    "cn0_degrade_db": 0.0,
    "noise_seed": 1,
    "headroom_db": 6.0,
    "clip_limit": 1.0e-4,
    "truth_step_s": None,
    "phases": {"clean_s": 150.0, "t1_s": 5.0, "t2_s": 20.0, "t4_s": 30.0},
    "pull": {
        "mode": "position",
        "frame": "enu",
        "azimuth_deg": 90.0,
        "elevation_deg": 0.0,
        "distance_m": 200.0,
        "profile": "s_curve",
        "speed_mps": 0.5,
        "abrupt": False,
    },
    "clock": {"bias_s": 0.0, "drift_sps": 0.0},
    "carrier": {
        "coherent": True,
        "initial_phase_deg": 0.0,
        "code_mismatch_chip": 0.0,
        "doppler_mismatch_hz": 0.0,
    },
    "prns": {"mode": "all_above_mask", "include": [], "exclude": []},
    "power": {"preset": "weak_then_6db"},
    "imu": {"rate_hz": 100.0, "grade": "tactical", "seed": 1},
    "selfcheck": True,
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_scene_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if "scenarios" in raw:
        defaults = _merge(DEFAULTS, raw.get("defaults") or {})
        scenes = []
        for item in raw["scenarios"]:
            scenes.append(prepare_scene(_merge(defaults, item)))
        return scenes
    return [prepare_scene(_merge(DEFAULTS, raw))]


def prepare_scene(scene):
    fs = float(scene["sampling_freq_hz"])
    if fs not in ALLOWED_FS:
        allowed = ", ".join(str(int(item / 1e6)) + " MHz" if item >= 1e6 else str(item) for item in ALLOWED_FS)
        raise ValueError(f"采样率只能是 {allowed}，收到 {fs}")
    scene["sampling_freq_hz"] = fs
    scene["power"] = normalize_power(scene.get("power"))
    scene["pull_profile"] = resolve_pull(scene.get("pull"))
    phases = scene["phases"]
    clean = float(phases["clean_s"])
    t1 = float(phases.get("t1_s", 5.0))
    t2 = float(phases["t2_s"])
    t4 = float(phases.get("t4_s", 30.0))
    if min(clean, t1, t2, t4) < 0.0:
        raise ValueError("阶段时长不能为负")
    profile = scene["pull_profile"]
    t_clean_end = clean
    t_T2 = clean + t1
    t_T3 = t_T2 + t2
    t_T4 = t_T3 + profile.duration_s
    t_end = t_T4 + t4
    scene["edges_s"] = {
        "t_clean_end": t_clean_end,
        "t_T2": t_T2,
        "t_T3": t_T3,
        "t_T4": t_T4,
        "t_end": t_end,
    }
    if scene.get("truth_step_s") is None:
        scene["truth_step_s"] = 0.001 if t_end <= 30.0 else 0.020
    scene["lever_arm_body_m"] = [float(v) for v in scene["lever_arm_body_m"]]
    if "name" not in scene or not scene["name"]:
        scene["name"] = "scenario"
    return scene
