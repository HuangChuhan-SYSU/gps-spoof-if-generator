#!/usr/bin/env python3
"""One shared clean IF and several north-pull mixtures.

Naming follows the earlier folders: v{speed}_{advantage}dB_1000m.
The clean file lasts as long as the slowest pull. Each mixture reuses that
authentic waveform and the same noise and quantization gain.
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/huangchuhan/INSOR")
sys.path.insert(0, str(ROOT))

from gps_sim_spoof.ephemeris import read_rinex_nav, select_ephemerides
from gps_sim_spoof.geodesy import ecef_to_enu, ecef_to_llh, enu_to_ecef, llh_to_ecef
from gps_sim_spoof.quantize import target_peak
from gps_sim_spoof.scene import DEFAULTS, _merge, prepare_scene
from gps_sim_spoof.signal import SignalModel
from gps_sim_spoof.trajectory import Trajectory


CLEAN_DIR = ROOT / "if_data" / "clean"
NAV_MAT = ROOT / "cleanDynamicNav.mat"
NAV = ROOT / "experiments" / "ds6_pull_out" / "inputs" / "ds6_brdc.rnx"
CLEAN_BIN = CLEAN_DIR / "clean.bin"
CLEAN_TXT = CLEAN_DIR / "clean.txt"
AUTH_TRAJ_PATH = CLEAN_DIR / "auth_traj.csv"

TOW0 = None
WEEK = 1614
FS = 2.5e6
SMOOTH_HZ = 0.2
LOW_UNTIL_S = 40.0
ALIGNED_HOLD_S = 10.0
PULL_START_S = LOW_UNTIL_S + ALIGNED_HOLD_S
PULL_M = 1000.0
HOLD_S = 50.0
LOW_DB = -6.0
CN0_DBHZ = 45.0
HEADROOM_DB = 10.0
BLOCK_S = 0.01
PRNS = [3, 6, 9, 14, 15, 18, 21, 22, 27, 29]
NOISE_SEED = 20261021
FIT = {}

# (advantage after the step, average pull speed). Names are v{speed}_{dB}dB_1000m.
CASES = (
    {"db": 6.0, "speed": 30.0},
    {"db": 12.0, "speed": 30.0},
    {"db": 3.0, "speed": 10.0},
    {"db": 0.0, "speed": 30.0},
    {"db": -3.0, "speed": 30.0},
    {"db": 0.0, "speed": 10.0},
    {"db": 3.0, "speed": 30.0},
)


def case_name(case):
    return "v{:.0f}_{:.0f}dB_1000m".format(case["speed"], case["db"])


def case_duration(case):
    return PULL_START_S + PULL_M / case["speed"] + HOLD_S


def navigation_extent():
    """Seconds and complex-sample count from the first nav epoch through the last."""
    import scipy.io as sio

    nav = sio.loadmat(str(NAV_MAT), squeeze_me=True, struct_as_record=False)["navSolutions"]
    rx = np.asarray(nav.rxTime, dtype=np.float64)
    span = float(rx[-1] - rx[0])
    return span, int(np.floor(span * FS))


def pull_state(t, pull_s):
    """North offset, rate and acceleration for one pull duration."""
    if t <= PULL_START_S:
        return 0.0, 0.0, 0.0
    u = t - PULL_START_S
    if u >= pull_s:
        return PULL_M, 0.0, 0.0
    tau = pull_s / 4.0
    amax = PULL_M / (2.0 * tau * tau)
    if u < tau:
        a = amax * u / tau
        v = 0.5 * amax * u * u / tau
        s = amax * u ** 3 / (6.0 * tau)
    elif u < 2.0 * tau:
        du = u - tau
        a = amax * (tau - du) / tau
        v = 0.5 * amax * tau + amax * du - 0.5 * amax * du * du / tau
        s = (
            amax * tau * tau / 6.0
            + 0.5 * amax * tau * du
            + 0.5 * amax * du * du
            - amax * du ** 3 / (6.0 * tau)
        )
    elif u < 3.0 * tau:
        du = u - 2.0 * tau
        a = -amax * du / tau
        v = amax * tau - 0.5 * amax * du * du / tau
        s = amax * tau * tau + amax * tau * du - amax * du ** 3 / (6.0 * tau)
    else:
        du = u - 3.0 * tau
        a = -amax * (tau - du) / tau
        v = 0.5 * amax * tau - amax * du + 0.5 * amax * du * du / tau
        s3 = amax * tau * tau * 11.0 / 6.0
        s = s3 + 0.5 * amax * tau * du - 0.5 * amax * du * du + amax * du ** 3 / (6.0 * tau)
    return s, v, a


def check_case(case):
    pull_s = PULL_M / case["speed"]
    duration = case_duration(case)
    samples = np.linspace(PULL_START_S, PULL_START_S + pull_s, 4001)
    states = np.array([pull_state(t, pull_s) for t in samples])
    end_s, end_v, end_a = pull_state(PULL_START_S + pull_s, pull_s)
    hold_s, hold_v, hold_a = pull_state(duration, pull_s)
    average = end_s / pull_s
    tau = pull_s / 4.0
    amax = PULL_M / (2.0 * tau * tau)
    if abs(end_s - PULL_M) > 1e-6 or abs(end_v) > 1e-6 or abs(end_a) > 1e-9:
        raise RuntimeError("{} does not stop at 1000 m".format(case_name(case)))
    if abs(hold_s - PULL_M) > 1e-6 or abs(hold_v) > 1e-9 or abs(hold_a) > 1e-9:
        raise RuntimeError("{} hold is not fixed".format(case_name(case)))
    if abs(average - case["speed"]) > 1e-6:
        raise RuntimeError("{} average speed {}".format(case_name(case), average))
    if abs(states[:, 2].max() - amax) > 1e-6 or abs(states[:, 2].min() + amax) > 1e-6:
        raise RuntimeError("{} acceleration peaks are not symmetric".format(case_name(case)))
    case["pull_s"] = pull_s
    case["duration"] = duration
    case["amax"] = amax
    case["peak_v"] = float(states[:, 1].max())
    case["tau"] = tau
    print(
        "{}: 1000 m in {:.3f} s, average {:.1f} m/s, peak {:.2f} m/s, amax {:.3f} m/s^2, advantage {:+.0f} dB".format(
            case_name(case), pull_s, average, case["peak_v"], amax, case["db"]
        )
    )


def scene_dict(clean_s=300.0):
    spec = {
        "name": "clean_dynamic_series",
        "sampling_freq_hz": FS,
        "gps_week": WEEK,
        "tow0_s": TOW0,
        "cn0_target_dbhz": CN0_DBHZ,
        "cn0_degrade_db": 0.0,
        "elevation_mask_deg": 5.0,
        "noise_seed": NOISE_SEED,
        "phases": {"clean_s": float(clean_s), "t1_s": 5.0, "t2_s": 8.0, "t4_s": 10.0},
        "pull": {
            "mode": "position",
            "profile": "constant_velocity",
            "speed_mps": 0.5,
            "distance_m": None,
            "duration_s": 10.0,
            "blend_s": 1.0,
            "abrupt": False,
            "azimuth_deg": 0.0,
            "elevation_deg": 0.0,
            "frame": "enu",
        },
        "power": {"preset": "match"},
        "prns": {"mode": "list", "include": PRNS, "exclude": []},
        "lever_arm_body_m": [0.0, 0.0, 0.0],
        "write_iq": False,
        "selfcheck": False,
    }
    return prepare_scene(_merge(DEFAULTS, spec))


def _write_traj(path, rows):
    with path.open("w", encoding="utf-8") as out:
        out.write("gps_week,tow_s,lat_deg,lon_deg,h_m,roll,pitch,yaw,v_e,v_n,v_u\n")
        for i in range(rows["tow_s"].size):
            out.write(
                "{},{:.6f},{:.10f},{:.10f},{:.4f},{:.8f},{:.8f},{:.8f},{:.6f},{:.6f},{:.6f}\n".format(
                    int(rows["gps_week"][i]),
                    rows["tow_s"][i],
                    rows["lat_deg"][i],
                    rows["lon_deg"][i],
                    rows["h_m"][i],
                    rows["roll"][i],
                    rows["pitch"][i],
                    rows["yaw"][i],
                    rows["v_e"][i],
                    rows["v_n"][i],
                    rows["v_u"][i],
                )
            )


def load_clean_rows(duration):
    global TOW0
    import scipy.io as sio
    from scipy.signal import butter, filtfilt

    nav = sio.loadmat(str(NAV_MAT), squeeze_me=True, struct_as_record=False)["navSolutions"]
    rx = np.asarray(nav.rxTime, dtype=np.float64)
    xyz = np.column_stack([nav.X, nav.Y, nav.Z]).astype(np.float64)
    rate = 1.0 / float(np.median(np.diff(rx)))
    smooth = filtfilt(*butter(2, SMOOTH_HZ / (rate / 2.0)), xyz, axis=0)
    vecef = np.gradient(smooth, rx, axis=0)
    TOW0 = float(rx[0])
    if rx[-1] < TOW0 + duration:
        raise RuntimeError("cleanDynamicNav ends before {:.1f} s".format(duration))
    keep = (rx >= TOW0 - 1.0) & (rx <= TOW0 + duration + 1.0)
    index = np.flatnonzero(keep)
    count = index.size
    lat = np.empty(count)
    lon = np.empty(count)
    height = np.empty(count)
    ve = np.empty(count)
    vn = np.empty(count)
    vu = np.empty(count)
    for k, i in enumerate(index):
        lat_r, lon_r, height[k] = ecef_to_llh(smooth[i])
        lat[k] = np.rad2deg(lat_r)
        lon[k] = np.rad2deg(lon_r)
        ve[k], vn[k], vu[k] = ecef_to_enu(vecef[i], lat_r, lon_r)
    interior = np.flatnonzero((rx >= TOW0 + 5.0) & (rx <= TOW0 + duration))
    resid = np.vstack([
        ecef_to_enu(xyz[i] - smooth[i], *ecef_to_llh(smooth[i])[:2]) for i in interior
    ])
    FIT["rms_e"], FIT["rms_n"], FIT["rms_u"] = np.sqrt(np.mean(resid ** 2, axis=0))
    FIT["horiz_p95"] = float(np.percentile(np.hypot(resid[:, 0], resid[:, 1]), 95))
    rows = {
        "gps_week": np.full(count, WEEK, dtype=np.float64),
        "tow_s": rx[index],
        "lat_deg": lat,
        "lon_deg": lon,
        "h_m": height,
        "roll": np.zeros(count),
        "pitch": np.zeros(count),
        "yaw": np.zeros(count),
        "v_e": ve,
        "v_n": vn,
        "v_u": vu,
    }
    _write_traj(AUTH_TRAJ_PATH, rows)
    print(
        "clean trajectory: TOW {:.6f}, {:.1f} Hz, residual rms E/N/U {:.1f}/{:.1f}/{:.1f} m".format(
            TOW0, SMOOTH_HZ, FIT["rms_e"], FIT["rms_n"], FIT["rms_u"]
        )
    )
    return rows


def spoof_rows_from(rows, pull_s):
    lat = rows["lat_deg"].copy()
    lon = rows["lon_deg"].copy()
    height = rows["h_m"].copy()
    vn = rows["v_n"].copy()
    for i, tow in enumerate(rows["tow_s"]):
        north, rate, _ = pull_state(float(tow - TOW0), pull_s)
        if north == 0.0 and rate == 0.0:
            continue
        lat_r = np.deg2rad(lat[i])
        lon_r = np.deg2rad(lon[i])
        xyz = llh_to_ecef(lat_r, lon_r, height[i]) + enu_to_ecef(
            np.array([0.0, north, 0.0]), lat_r, lon_r
        )
        lat_r, lon_r, height[i] = ecef_to_llh(xyz)
        lat[i] = np.rad2deg(lat_r)
        lon[i] = np.rad2deg(lon_r)
        vn[i] += rate
    return {
        "gps_week": rows["gps_week"],
        "tow_s": rows["tow_s"],
        "lat_deg": lat,
        "lon_deg": lon,
        "h_m": height,
        "roll": rows["roll"],
        "pitch": rows["pitch"],
        "yaw": rows["yaw"],
        "v_e": rows["v_e"].copy(),
        "v_n": vn,
        "v_u": rows["v_u"].copy(),
    }


def check_trajectory(auth_traj, spoof_traj, case):
    pull_s = case["pull_s"]
    times = [0.0, 39.0, 45.0, 50.0, PULL_START_S + 0.5 * pull_s, PULL_START_S + pull_s, case["duration"]]
    lines = []
    for file_t in times:
        auth = auth_traj.at(WEEK, TOW0 + file_t)
        spoof = spoof_traj.at(WEEK, TOW0 + file_t)
        enu = ecef_to_enu(spoof["xyz"] - auth["xyz"], auth["lat"], auth["lon"])
        rate = spoof["vn"][1] - auth["vn"][1]
        expect, expect_rate, _ = pull_state(file_t, pull_s)
        if abs(enu[1] - expect) > 0.05 or abs(enu[0]) > 0.05 or abs(enu[2]) > 0.05:
            raise RuntimeError("{} offset at {:.3f} s is {}".format(case_name(case), file_t, enu))
        if abs(rate - expect_rate) > 0.05:
            raise RuntimeError("{} rate at {:.3f} s is {:.4f}".format(case_name(case), file_t, rate))
        lines.append(
            "  t={:7.2f} s  东 {:+7.3f} m  北 {:+9.3f} m  天 {:+7.3f} m  北向速度 {:+7.3f} m/s".format(
                file_t, enu[0], enu[1], enu[2], rate
            )
        )
    return lines


def amplitude_scale(file_t, db):
    if file_t < LOW_UNTIL_S:
        return 10.0 ** (LOW_DB / 20.0)
    return 10.0 ** (db / 20.0)


def _quantize(samples, gain):
    scaled_i = np.clip(np.rint(np.real(samples) * gain), -32768, 32767)
    scaled_q = np.clip(np.rint(np.imag(samples) * gain), -32768, 32767)
    peak = max(float(np.max(np.abs(scaled_i))), float(np.max(np.abs(scaled_q))))
    packed = np.empty(samples.size * 2, dtype="<i2")
    packed[0::2] = scaled_i.astype("<i2")
    packed[1::2] = scaled_q.astype("<i2")
    return packed, peak


_CTX = {}


def _render_second(second):
    auth = _CTX["auth"]
    cases = _CTX["cases"]
    gain = _CTX["gain"]
    sigma = _CTX["sigma"]
    n_clean = _CTX["n_clean"]
    start = second * int(FS)
    if start >= n_clean:
        return second, 0.0, [0.0] * len(cases)
    count_total = min(int(FS), n_clean - start)
    block = int(BLOCK_S * FS)
    rng = np.random.default_rng([NOISE_SEED, second])
    peak_clean = 0.0
    peak_mixed = [0.0] * len(cases)
    clean_pack = np.empty(count_total * 2, dtype="<i2")
    mixed_packs = [
        np.empty(count_total * 2, dtype="<i2") if start < case["n"] else None
        for case in cases
    ]
    cursor = 0
    for offset in range(0, count_total, block):
        count = min(block, count_total - offset)
        file_t = (start + offset) / FS
        tow = TOW0 + file_t
        auth_iq, _, _ = auth.render(tow, count, FS, PRNS)
        noise = sigma * (rng.standard_normal(count) + 1j * rng.standard_normal(count))
        clean = auth_iq + noise
        packed, peak = _quantize(clean, gain)
        peak_clean = max(peak_clean, peak)
        clean_pack[cursor:cursor + count * 2] = packed
        for index, case in enumerate(cases):
            if mixed_packs[index] is None or start + offset >= case["n"]:
                continue
            use = min(count, case["n"] - (start + offset))
            spoof_iq, _, _ = case["model"].render(tow, use, FS, PRNS)
            spoof_iq *= amplitude_scale(file_t, case["db"])
            packed, peak = _quantize(clean[:use] + spoof_iq, gain)
            peak_mixed[index] = max(peak_mixed[index], peak)
            mixed_packs[index][cursor:cursor + use * 2] = packed
        cursor += count * 2
    if _CTX.get("write_clean", True):
        with CLEAN_BIN.open("r+b") as handle:
            handle.seek(start * 4)
            clean_pack.tofile(handle)
    for case, packed in zip(cases, mixed_packs):
        if packed is None:
            continue
        nbytes = min(count_total, max(0, case["n"] - start)) * 4
        with case["path"].open("r+b") as handle:
            handle.seek(start * 4)
            handle.write(packed.tobytes()[:nbytes])
    return second, peak_clean, peak_mixed


def write_descriptions(gain, peak_clean, peak_mixed, n_clean, elapsed_s, write_clean_txt=True):
    scale_low = 10.0 ** (LOW_DB / 20.0)
    full_scale = 32767.0
    clean_headroom = 20.0 * np.log10(full_scale / max(peak_clean, 1.0))
    names = [case_name(case) for case in _CTX["cases"]]
    clean_lines = [
        "真实中频：由 cleanDynamicNav 平滑轨迹生成，供本组全部欺骗场景共用",
        "",
        "路径: {}".format(CLEAN_BIN),
        "格式: 复数基带，I/Q 交织 int16，小端",
        "采样率: {:.0f} Hz".format(FS),
        "中频: 0 Hz",
        "时长: {:.3f} s".format(n_clean / FS),
        "样本数: {} 个复样本，{} 字节".format(n_clean, n_clean * 4),
        "GPS 周: {}".format(WEEK),
        "文件起点 TOW: {:.6f} s".format(TOW0),
        "轨迹: {}".format(AUTH_TRAJ_PATH),
        "来源: {}".format(NAV_MAT),
        "平滑: {:.1f} Hz 零相位低通，相对原始解算的残差均方根 东 {:.1f} m，北 {:.1f} m，天 {:.1f} m，水平 95% {:.1f} m".format(
            SMOOTH_HZ, FIT["rms_e"], FIT["rms_n"], FIT["rms_u"], FIT["horiz_p95"]
        ),
        "时长取最慢一组牵引所需的长度。较快的混合文件只使用这段真实信号的前一段，噪声序列相同。",
        "量化增益: {:.6f}，按本组最大欺骗优势 {:.0f} dB 留出余量，各混合文件使用同一增益。".format(
            gain, max(case["db"] for case in _CTX["cases"])
        ),
        "量化后峰值: {:.0f} / 32767，余量 {:.2f} dB".format(peak_clean, clean_headroom),
        "对应混合文件: {}".format("，".join(names)),
        "",
    ]
    if write_clean_txt:
        CLEAN_TXT.write_text("\n".join(clean_lines), encoding="utf-8")
    for case, peak in zip(_CTX["cases"], peak_mixed):
        headroom = 20.0 * np.log10(full_scale / max(peak, 1.0))
        scale_high = 10.0 ** (case["db"] / 20.0)
        lines = [
            "混合中频：共用真实信号 + 北向位置牵引欺骗信号",
            "",
            "文件",
            "  路径: {}".format(case["path"]),
            "  真实信号: {}".format(CLEAN_BIN),
            "  命名: {}，速度 {:.0f} m/s，阶跃后功率优势 {:.0f} dB，北向 1000 m".format(
                case_name(case), case["speed"], case["db"]
            ),
            "  格式: 复数基带，I/Q 交织 int16，小端",
            "  采样率: {:.0f} Hz".format(FS),
            "  中频: 0 Hz",
            "  时长: {:.3f} s".format(case["duration"]),
            "  样本数: {} 个复样本，{} 字节".format(case["n"], case["n"] * 4),
            "  量化增益: {:.6f}，与真实文件相同".format(gain),
            "  混合峰值: {:.0f} / 32767，余量 {:.2f} dB".format(peak, headroom),
            "  噪声与 {} 的对应时段相同。混合文件是真实信号叠加欺骗信号后再量化。".format(CLEAN_BIN),
            "",
            "真实轨迹",
            "  来源: {}".format(NAV_MAT),
            "  {:.1f} Hz 零相位低通。平滑轨迹: {}".format(SMOOTH_HZ, AUTH_TRAJ_PATH),
            "",
            "时间与星历",
            "  GPS 周: {}".format(WEEK),
            "  文件起点 TOW: {:.6f} s".format(TOW0),
            "  星历: {}".format(NAV),
            "  欺骗轨迹: {}".format(case["traj"]),
            "  卫星 PRN: {}".format(", ".join(str(prn) for prn in PRNS)),
            "  真实信号目标载噪比: {:.1f} dB-Hz（天顶）".format(CN0_DBHZ),
            "  噪声种子: {}".format(NOISE_SEED),
            "",
            "功率（相对同一颗真实卫星的幅度）",
            "  0–{:.0f} s: {:.1f} dB，幅度比 {:.6f}".format(LOW_UNTIL_S, LOW_DB, scale_low),
            "  {:.0f} s 起阶跃为 {:+.1f} dB，幅度比 {:.6f}，此后保持到文件结束".format(
                LOW_UNTIL_S, case["db"], scale_high
            ),
            "  {:.0f}–{:.0f} s: 位置仍与真实轨迹重合，高功率保持 {:.0f} s".format(
                LOW_UNTIL_S, PULL_START_S, ALIGNED_HOLD_S
            ),
            "",
            "欺骗轨迹",
            "  先在平滑后的真实轨迹上加北向位移，写成欺骗轨迹，再按该轨迹渲染。",
            "  0–{:.0f} s: 与真实轨迹重合。".format(PULL_START_S),
            "  {:.3f}–{:.3f} s: 向北牵引 {:.0f} m，历时 {:.3f} s。".format(
                PULL_START_S, PULL_START_S + case["pull_s"], PULL_M, case["pull_s"]
            ),
            "  平均牵引速度 {:.1f} m/s，峰值速度 {:.2f} m/s。".format(case["speed"], case["peak_v"]),
            "  加速度分四段，每段 {:.3f} s：0 → {:+.3f} → 0 → {:+.3f} → 0 m/s^2。".format(
                case["tau"], case["amax"], -case["amax"]
            ),
            "  前两段加速度线性增加再线性降低，后两段以相反符号制动，结束时相对速度回到 0。",
            "  {:.3f}–{:.3f} s: 北向误差保持 {:.0f} m，共 {:.0f} s。".format(
                PULL_START_S + case["pull_s"], case["duration"], PULL_M, HOLD_S
            ),
            "",
            "轨迹核对（欺骗天线减真实天线）",
            *case["lines"],
            "",
            "生成耗时: {:.0f} s".format(elapsed_s),
            "",
        ]
        case["txt"].write_text("\n".join(lines), encoding="utf-8")


def main(selected=None, write_clean=True, gain=None):
    global TOW0
    chosen = list(CASES if selected is None else selected)
    for case in chosen:
        check_case(case)
    span, n_clean = navigation_extent()
    if max(case["duration"] for case in chosen) > span:
        raise RuntimeError("a spoof scenario is longer than cleanDynamicNav")
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_clean_rows(span)
    auth_traj = Trajectory(rows)
    if not auth_traj.covers(WEEK, TOW0, TOW0 + (n_clean - 1) / FS):
        raise RuntimeError("authentic trajectory does not cover the clean file")
    nav = read_rinex_nav(NAV)
    eph = select_ephemerides(nav, WEEK, TOW0, TOW0 + span)
    missing = [prn for prn in PRNS if prn not in eph]
    if missing:
        raise RuntimeError("missing ephemerides {}".format(missing))
    eph = {prn: eph[prn] for prn in PRNS}
    scene = scene_dict(clean_s=span + 50.0)
    auth = SignalModel(scene, auth_traj, eph, nav["alpha"], nav["beta"])
    if sorted(auth.spoofed) != PRNS:
        raise RuntimeError("visible PRNs differ from the requested list: {}".format(sorted(auth.spoofed)))
    for case in chosen:
        folder = ROOT / "if_data" / case_name(case)
        folder.mkdir(parents=True, exist_ok=True)
        case["path"] = folder / "mixed.bin"
        case["txt"] = folder / "mixed.txt"
        case["traj"] = folder / "spoof_traj.csv"
        case["n"] = int(round(case["duration"] * FS))
        spoof_rows = spoof_rows_from(rows, case["pull_s"])
        _write_traj(case["traj"], spoof_rows)
        spoof_traj = Trajectory(spoof_rows)
        if not spoof_traj.covers(WEEK, TOW0, TOW0 + case["duration"]):
            raise RuntimeError("{} trajectory is short".format(case_name(case)))
        case["lines"] = check_trajectory(auth_traj, spoof_traj, case)
        case["model"] = SignalModel(scene, spoof_traj, eph, nav["alpha"], nav["beta"])
        print("trajectory check passed:", case_name(case))
    max_db = max(case["db"] for case in CASES)
    sigma = np.sqrt(FS / (2.0 * auth.cn0_hz))
    if gain is None:
        gain = target_peak(HEADROOM_DB) / (auth.peak_bound(FS) * (1.0 + 10.0 ** (max_db / 20.0)))
    print("quantization gain {:.6f}".format(gain))
    n_render = n_clean if write_clean else max(case["n"] for case in chosen)
    if write_clean:
        with CLEAN_BIN.open("wb") as handle:
            handle.truncate(n_clean * 4)
    for case in chosen:
        with case["path"].open("wb") as handle:
            handle.truncate(case["n"] * 4)
    _CTX.update(auth=auth, cases=list(chosen), gain=gain, sigma=sigma, n_clean=n_render, write_clean=write_clean)
    n_seconds = int(np.ceil(n_render / FS))
    workers = min(16, max(1, mp.cpu_count() // 2))
    t0 = time.time()
    peak_clean = 0.0
    peak_mixed = [0.0] * len(chosen)
    with mp.get_context("fork").Pool(workers) as pool:
        for second, clean_peak, mixed_peaks in pool.imap_unordered(_render_second, range(n_seconds)):
            peak_clean = max(peak_clean, clean_peak)
            peak_mixed = [max(a, b) for a, b in zip(peak_mixed, mixed_peaks)]
            if second % 10 == 0 or second == n_seconds - 1:
                print(
                    "t={:6.1f}s  clean_peak={:.0f}  mixed_peaks={}  elapsed={:.0f}s".format(
                        second, peak_clean, " ".join("{:.0f}".format(p) for p in peak_mixed), time.time() - t0
                    ),
                    flush=True,
                )
    elapsed = time.time() - t0
    write_descriptions(gain, peak_clean, peak_mixed, n_clean if write_clean else n_render, elapsed, write_clean)
    print(
        "done in {:.0f}s, {}".format(
            elapsed,
            ", ".join("{}={}".format(case_name(case), case["path"].stat().st_size) for case in chosen),
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="folder names to generate, for example v30_0dB_1000m")
    parser.add_argument("--no-clean", action="store_true", help="do not rewrite the shared clean IF")
    parser.add_argument("--gain", type=float, default=None, help="quantization gain shared with clean.bin")
    args = parser.parse_args()
    if args.only:
        known = {case_name(case): case for case in CASES}
        missing = [name for name in args.only if name not in known]
        if missing:
            raise SystemExit("unknown scenario {}".format(", ".join(missing)))
        main([known[name] for name in args.only], write_clean=not args.no_clean, gain=args.gain)
    else:
        main(write_clean=not args.no_clean, gain=args.gain)
