"""Sample-loop driver: authentic state, spoof state, shared nav bits, one quantizer."""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.io import savemat

from .constants import DEFAULT_HEADROOM_DB, INT16_FULL_SCALE
from .ephemeris import read_rinex_nav, select_ephemerides, write_rinex_nav
from .quantize import scale_block, target_peak
from .scene import prepare_scene
from .signal import SignalModel
from .trajectory import (
    initial_avp,
    read_csv_table,
    read_imu_csv,
    reference_avp,
    synthesize_imu,
    Trajectory,
)


def build_model(trajectory, nav, scene):
    if "gps_week" not in scene or scene.get("gps_week") is None:
        scene["gps_week"] = int(trajectory.week[0])
    if scene.get("tow0_s") is None:
        scene["tow0_s"] = float(trajectory.tow[0])
    scene = prepare_scene(scene) if "pull_profile" not in scene else scene
    week = int(scene["gps_week"])
    tow0 = float(scene["tow0_s"])
    tow1 = tow0 + float(scene["edges_s"]["t_end"])
    if not trajectory.covers(week, tow0, tow1):
        raise ValueError("轨迹没有覆盖整段仿真时间")
    selected = select_ephemerides(nav, week, tow0, tow1)
    return SignalModel(scene, trajectory, selected, nav["alpha"], nav["beta"])


def _eph_struct(ephemerides):
    names = [
        "PRN", "weekNumber", "accuracy", "health", "T_GD", "IODC", "t_oc",
        "a_f2", "a_f1", "a_f0", "IODE_sf2", "IODE_sf3", "C_rs", "deltan", "M_0",
        "C_uc", "e", "C_us", "sqrtA", "t_oe", "C_ic", "omega_0", "C_is", "i_0",
        "C_rc", "omega", "omegaDot", "iDot", "TOW",
    ]
    dtype = [(name, "f8") for name in names] + [("idValid", "f8", (5,))]
    array = np.zeros(32, dtype=dtype)
    for eph in ephemerides.values():
        slot = int(eph["PRN"]) - 1
        if not 0 <= slot < 32:
            continue
        for name in names:
            array[slot][name] = float(eph.get(name, 0.0))
        array[slot]["idValid"] = np.array([1.0, 2.0, 3.0, 0.0, 0.0])
    return array


def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _append_truth(store, snapshot):
    store["time_tow_s"].append(snapshot["tow_s"])
    store["file_s"].append(snapshot["file_s"])
    store["true_llh"].append(snapshot["true_llh"])
    store["fake_llh"].append(snapshot["fake_llh"])
    store["true_ecef"].append(snapshot["true_ecef"])
    store["fake_ecef"].append(snapshot["fake_ecef"])
    store["offset_enu_m"].append(snapshot["offset_enu_m"])
    store["offset_vel_enu_mps"].append(snapshot["offset_vel_enu_mps"])
    for row in snapshot["satellites"]:
        bucket = store["satellites"].setdefault(str(row["prn"]), {key: [] for key in (
            "spoofed", "elevation_deg", "azimuth_deg", "code_diff_chip", "code_diff_m",
            "doppler_diff_hz", "carrier_diff_rad", "advantage_db", "rho_auth_m",
            "rho_spoof_m", "los_dot_dp_m", "doppler_auth_hz", "doppler_spoof_hz",
            "f_code_auth_hz", "f_code_spoof_hz", "rhodot_auth_mps", "rhodot_spoof_mps",
            "los_range_error_m",
        )})
        bucket["spoofed"] = bool(row["spoofed"])
        for key in bucket:
            if key == "spoofed":
                continue
            bucket[key].append(row[key])


def run_scenario(traj_path, imu_path, nav_path, scene, out_root, selfcheck=True):
    trajectory = Trajectory(read_csv_table(traj_path))
    nav = read_rinex_nav(nav_path)
    model = build_model(trajectory, nav, scene)
    out_dir = Path(out_root) / model.scene["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    nav_dir = out_dir / "nav"
    nav_dir.mkdir(exist_ok=True)
    shutil.copyfile(nav_path, nav_dir / Path(nav_path).name)
    write_rinex_nav(nav_dir / "broadcast.rnx", list(model.ephemerides.values()), model.week, model.alpha, model.beta)
    savemat(
        nav_dir / "eph.mat",
        {"eph": _eph_struct(model.ephemerides), "ionoAlpha": model.alpha, "ionoBeta": model.beta},
        do_compression=True,
    )

    week = model.week
    tow0 = model.tow0
    tow1 = tow0 + model.edges["t_end"]
    if imu_path:
        imu = read_imu_csv(imu_path)
        sensor_errors_applied = False
    else:
        imu, sensor_errors_applied = synthesize_imu(
            trajectory, week, tow0, tow1, model.scene.get("imu") or {}
        )
    avp0 = initial_avp(trajectory, week, tow0)
    attitude_valid = bool(trajectory.attitude_valid)
    reference = reference_avp(trajectory, week, imu)
    clean_offset = float(tow0)
    savemat(
        out_dir / "ins.mat",
        {
            "imu": imu,
            "avp0": avp0.reshape(9, 1),
            "cleanOffset_s": np.array([[clean_offset]]),
            "attitudeValid": np.array([[1.0 if attitude_valid else 0.0]]),
            "sensorErrorsApplied": np.array([[1.0 if sensor_errors_applied else 0.0]]),
        },
        do_compression=True,
    )
    savemat(out_dir / "reference.mat", {"avpRegularizedReference": reference}, do_compression=True)

    quant = {"gain": 0.0, "clip_fraction": 0.0, "n_samples": 0, "peak_abs": 0.0, "headroom_db": None}
    truth = None
    if model.scene.get("write_iq", True):
        quant, truth = _write_iq(model, out_dir)
    else:
        truth = _truth_only(model)

    profile = model.profile
    payload = {
        "name": model.scene["name"],
        "gps_week": week,
        "tow0_s": tow0,
        "t_clean_end": model.edges["t_clean_end"],
        "t_T2": model.edges["t_T2"],
        "t_T3": model.edges["t_T3"],
        "t_T4": model.edges["t_T4"],
        "t_end": model.edges["t_end"],
        "boundaries_tow_s": {
            "t_clean_end": tow0 + model.edges["t_clean_end"],
            "t_T2": tow0 + model.edges["t_T2"],
            "t_T3": tow0 + model.edges["t_T3"],
            "t_T4": tow0 + model.edges["t_T4"],
        },
        "sampling_freq_hz": model.scene["sampling_freq_hz"],
        "n_samples": quant["n_samples"],
        "duration_s": quant["n_samples"] / model.scene["sampling_freq_hz"] if quant["n_samples"] else model.edges["t_end"],
        "noise_seed": int(model.scene["noise_seed"]),
        "cn0_target_dbhz": float(model.scene["cn0_target_dbhz"]),
        "cn0_degrade_db": float(model.scene["cn0_degrade_db"]),
        "cleanOffset_s": clean_offset,
        "cleanOffsetFromFirstImu_s": float(clean_offset - imu[0, 6]),
        "attitudeValid": attitude_valid,
        "sensorErrorsApplied": sensor_errors_applied,
        "lever_arm_body_m": model.lever.tolist(),
        "spoofed_prns": sorted(model.spoofed),
        "pull": {
            "mode": model.scene["pull"].get("mode", "position"),
            "frame": model.scene["pull"].get("frame", "enu"),
            "azimuth_deg": model.scene["pull"].get("azimuth_deg"),
            "elevation_deg": model.scene["pull"].get("elevation_deg"),
            "profile": profile.kind,
            "abrupt": profile.abrupt,
            "commanded_distance_m": profile.meta.get("commanded_distance_m"),
            "commanded_duration_s": profile.meta.get("commanded_duration_s"),
            "commanded_speed_mps": profile.meta.get("commanded_speed_mps"),
            "achieved_distance_m": profile.distance_m,
            "achieved_duration_s": profile.duration_s,
            "achieved_speed_mps": profile.speed_mps,
        },
        "power": {
            "curve": model.power["curve"],
            "t2_start_db": model.power["t2_start_db"],
            "t2_end_db": model.power["t2_end_db"],
            "t3_end_db": model.power["t3_end_db"],
            "per_prn": model.power["per_prn"],
        },
        "carrier": model.scene["carrier"],
        "clock": model.scene["clock"],
        "quantization": quant,
        "truth_step_s": truth["truth_step_s"],
        "time_tow_s": truth["time_tow_s"],
        "file_s": truth["file_s"],
        "true_llh_rad_m": truth["true_llh"],
        "fake_llh_rad_m": truth["fake_llh"],
        "true_ecef_m": truth["true_ecef"],
        "fake_ecef_m": truth["fake_ecef"],
        "offset_enu_m": truth["offset_enu_m"],
        "offset_vel_enu_mps": truth["offset_vel_enu_mps"],
        "satellites": truth["satellites"],
    }
    with open(out_dir / "truth.json", "w", encoding="utf-8") as handle:
        json.dump(_json_ready(payload), handle, ensure_ascii=False, indent=2)
    savemat(
        out_dir / "truth.mat",
        {
            "gpsWeek": np.array([[week]]),
            "tow0_s": np.array([[tow0]]),
            "t_clean_end": np.array([[payload["t_clean_end"]]]),
            "t_T2": np.array([[payload["t_T2"]]]),
            "t_T3": np.array([[payload["t_T3"]]]),
            "t_T4": np.array([[payload["t_T4"]]]),
            "file_s": np.asarray(truth["file_s"], dtype=np.float64),
            "true_ecef_m": np.asarray(truth["true_ecef"], dtype=np.float64),
            "fake_ecef_m": np.asarray(truth["fake_ecef"], dtype=np.float64),
            "offset_enu_m": np.asarray(truth["offset_enu_m"], dtype=np.float64),
            "offset_vel_enu_mps": np.asarray(truth["offset_vel_enu_mps"], dtype=np.float64),
            "quantGain": np.array([[quant["gain"]]]),
            "clipFraction": np.array([[quant["clip_fraction"]]]),
            "samplingFreq_Hz": np.array([[model.scene["sampling_freq_hz"]]]),
            "noiseSeed": np.array([[model.scene["noise_seed"]]]),
            "nSamples": np.array([[quant["n_samples"]]]),
        },
        do_compression=True,
    )
    report = {"passed": True, "checks": [], "out_dir": str(out_dir)}
    if selfcheck and model.scene.get("selfcheck", True):
        from .selfcheck import run_selfcheck

        report = run_selfcheck(model, out_dir, payload)
    _write_report(out_dir / "report.txt", model, payload, report)
    report["out_dir"] = str(out_dir)
    return report


def _empty_truth():
    return {
        "time_tow_s": [],
        "file_s": [],
        "true_llh": [],
        "fake_llh": [],
        "true_ecef": [],
        "fake_ecef": [],
        "offset_enu_m": [],
        "offset_vel_enu_mps": [],
        "satellites": {},
        "truth_step_s": 0.01,
    }


def _truth_only(model):
    store = _empty_truth()
    step = float(model.scene["truth_step_s"])
    store["truth_step_s"] = step
    t = model.tow0
    end = model.tow0 + model.edges["t_end"]
    while t <= end + 0.1 * step:
        _append_truth(store, model.state_at(min(t, end)))
        t += step
    return store


def _write_iq(model, out_dir):
    fs = float(model.scene["sampling_freq_hz"])
    n_total = int(round(model.edges["t_end"] * fs))
    block = int(round(0.01 * fs))
    gain = target_peak(model.scene.get("headroom_db", DEFAULT_HEADROOM_DB)) / model.peak_bound(fs)
    paths = {"mixed": out_dir / "mixed.bin"}
    if model.scene.get("write_clean", True):
        paths["clean"] = out_dir / "clean.bin"
    if model.scene.get("write_spoof", True):
        paths["spoof"] = out_dir / "spoof.bin"
    for _ in range(4):
        quant, truth = _pass(model, fs, n_total, block, gain, paths)
        limit = float(model.scene.get("clip_limit", 1.0e-4))
        if quant["clip_fraction"] <= limit:
            break
        gain *= 0.5
    else:
        quant["headroom_db"] = 20.0 * np.log10(INT16_FULL_SCALE / quant["peak_abs"]) if quant["peak_abs"] else None
        return quant, truth
    quant["headroom_db"] = (
        20.0 * np.log10(INT16_FULL_SCALE / quant["peak_abs"]) if quant["peak_abs"] else float("inf")
    )
    return quant, truth


def _pass(model, fs, n_total, block, gain, paths):
    handles = {name: open(path, "wb") for name, path in paths.items()}
    rng = np.random.default_rng(int(model.scene["noise_seed"]))
    sigma = model.noise_sigma(fs)
    clipped = 0
    written = 0
    peak = 0
    store = _empty_truth()
    store["truth_step_s"] = 0.01
    next_truth = model.tow0
    try:
        cursor = 0
        while cursor < n_total:
            n = min(block, n_total - cursor)
            tow = model.tow0 + cursor / fs
            auth, spoof, snapshot = model.render(tow, n, fs)
            if snapshot["tow_s"] + 1e-9 >= next_truth:
                _append_truth(store, snapshot)
                next_truth += 0.01
            noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            mixed = auth + spoof + noise
            channels = {"mixed": mixed, "clean": auth, "spoof": spoof}
            for name, handle in handles.items():
                iq, nclip = scale_block(channels[name], gain)
                handle.write(iq.tobytes())
                if name == "mixed":
                    clipped += nclip
                    if iq.size:
                        peak = max(peak, int(np.max(np.abs(iq.astype(np.int32)))))
            written += n
            cursor += n
            done_s = cursor / fs
            if abs(done_s - round(done_s)) < (block / fs) * 0.6 or cursor >= n_total:
                print(f"  {model.scene['name']}: {done_s:.1f}/{model.edges['t_end']:.1f} s", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    return {
        "gain": float(gain),
        "clip_fraction": float(clipped / written) if written else 0.0,
        "n_samples": int(written),
        "peak_abs": float(peak),
    }, store


def _write_report(path, model, payload, report):
    lines = [
        f"场景: {payload['name']}",
        f"结果: {'通过' if report.get('passed', False) else '失败'}",
        f"GPS周: {payload['gps_week']}",
        f"起始TOW_s: {payload['tow0_s']:.3f}",
        f"t_clean_end_s: {payload['t_clean_end']:.3f}",
        f"t_T2_s: {payload['t_T2']:.3f}",
        f"t_T3_s: {payload['t_T3']:.3f}",
        f"t_T4_s: {payload['t_T4']:.3f}",
        f"采样率_Hz: {payload['sampling_freq_hz']:.0f}",
        f"样本数: {payload['n_samples']}",
        f"量化增益: {payload['quantization'].get('gain')}",
        f"削顶比例: {payload['quantization'].get('clip_fraction')}",
        f"峰值余量_dB: {payload['quantization'].get('headroom_db')}",
        f"噪声种子: {payload['noise_seed']}",
        f"cleanOffset_s: {payload['cleanOffset_s']:.6f}",
        f"相对首条IMU_s: {payload['cleanOffsetFromFirstImu_s']:.6f}",
        f"欺骗PRN: {payload['spoofed_prns']}",
        (
            "牵引: 目标距离 {c} m, 实现距离 {a:.3f} m, 实现时长 {d:.3f} s, 峰值速度 {v:.4f} m/s, 剖面 {p}".format(
                c=payload["pull"]["commanded_distance_m"],
                a=payload["pull"]["achieved_distance_m"],
                d=payload["pull"]["achieved_duration_s"],
                v=payload["pull"]["achieved_speed_mps"],
                p=payload["pull"]["profile"],
            )
        ),
        (
            "功率: T2 {a} -> {b} dB, T3 终点 {c} dB, 曲线 {curve}".format(
                a=payload["power"]["t2_start_db"],
                b=payload["power"]["t2_end_db"],
                c=payload["power"]["t3_end_db"],
                curve=payload["power"]["curve"],
            )
        ),
        "",
        "接收机设置:",
        f"  settings.samplingFreq = {payload['sampling_freq_hz']:.0f};",
        f"  settings.fileName = '{Path(report.get('out_dir', path.parent)) / 'mixed.bin'}';",
        "  settings.fileType = 2; settings.IF = 0; settings.dataType = 'int16'; settings.byteOrder = 'ieee-le';",
        f"  settings.insFile = '{Path(report.get('out_dir', path.parent)) / 'ins.mat'}';",
        f"  settings.referenceFile = '{Path(report.get('out_dir', path.parent)) / 'reference.mat'}';",
        "  settings.startTime_s = 0;",
        f"  % cleanOffset_s 已在 ins.mat 中，IMU 时间减该值等于 I/Q 文件时间。",
        "",
        "自检:",
    ]
    for check in report.get("checks", []):
        flag = "通过" if check["passed"] else "失败"
        lines.append(f"  [{flag}] {check['name']}: {check['detail']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
