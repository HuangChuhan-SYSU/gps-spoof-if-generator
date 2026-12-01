#!/usr/bin/env python3
"""Slow north pulls on the current clean.bin: 5 m/s to 1000 m, 2.5 m/s to 600 m.

Both are +3 dB after 40 s, keep the 10 s aligned high-power segment, then pull
and hold for 50 s. Authentic samples are read back from clean.bin in the
quantized int16 domain, so the mixture is the stored real signal plus the
rendered spoof, at the shared quantization gain.
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/huangchuhan/INSOR")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_series as series

from gps_sim_spoof.ephemeris import read_rinex_nav, select_ephemerides
from gps_sim_spoof.geodesy import ecef_to_enu, ecef_to_llh, enu_to_ecef, llh_to_ecef
from gps_sim_spoof.signal import SignalModel
from gps_sim_spoof.trajectory import Trajectory


GAIN = 23.058725
DB = 3.0
HOLD_S = 50.0

CASES = (
    {"distance": 1000.0, "speed": 5.0, "name": "v5_3dB_1000m"},
    {"distance": 600.0, "speed": 2.5, "name": "v2.5_3dB_600m"},
)


def pull_state(t, pull_s, distance):
    if t <= series.PULL_START_S:
        return 0.0, 0.0, 0.0
    u = t - series.PULL_START_S
    if u >= pull_s:
        return distance, 0.0, 0.0
    tau = pull_s / 4.0
    amax = distance / (2.0 * tau * tau)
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


def prepare_case(case):
    distance, speed = case["distance"], case["speed"]
    case["pull_s"] = distance / speed
    case["duration"] = series.PULL_START_S + case["pull_s"] + HOLD_S
    case["tau"] = case["pull_s"] / 4.0
    case["amax"] = distance / (2.0 * case["tau"] ** 2)
    case["peak_v"] = 2.0 * speed
    case["n"] = int(round(case["duration"] * series.FS))
    samples = np.linspace(series.PULL_START_S, series.PULL_START_S + case["pull_s"], 4001)
    states = np.array([pull_state(t, case["pull_s"], distance) for t in samples])
    end_s, end_v, end_a = pull_state(series.PULL_START_S + case["pull_s"], case["pull_s"], distance)
    hold_s, hold_v, hold_a = pull_state(case["duration"], case["pull_s"], distance)
    average = end_s / case["pull_s"]
    if abs(end_s - distance) > 1e-6 or abs(end_v) > 1e-6 or abs(end_a) > 1e-9:
        raise RuntimeError("{} does not stop at {:.0f} m".format(case["name"], distance))
    if abs(hold_s - distance) > 1e-6 or abs(hold_v) > 1e-9 or abs(hold_a) > 1e-9:
        raise RuntimeError("{} hold is not fixed".format(case["name"]))
    if abs(average - speed) > 1e-6:
        raise RuntimeError("{} average speed {:.6f}".format(case["name"], average))
    if abs(states[:, 2].max() - case["amax"]) > 1e-6 or abs(states[:, 2].min() + case["amax"]) > 1e-6:
        raise RuntimeError("{} acceleration peaks are not symmetric".format(case["name"]))
    folder = ROOT / "if_data" / case["name"]
    folder.mkdir(parents=True, exist_ok=True)
    case["path"] = folder / "mixed.bin"
    case["txt"] = folder / "mixed.txt"
    case["traj"] = folder / "spoof_traj.csv"
    print(
        "{}: {:.0f} m in {:.1f} s, average {:.1f} m/s, peak {:.2f} m/s, amax {:.4f} m/s^2, "
        "duration {:.1f} s, advantage {:+.0f} dB".format(
            case["name"], distance, case["pull_s"], average, case["peak_v"], case["amax"],
            case["duration"], DB,
        )
    )


def spoof_rows(rows, pull_s, distance):
    lat = rows["lat_deg"].copy()
    lon = rows["lon_deg"].copy()
    height = rows["h_m"].copy()
    vn = rows["v_n"].copy()
    for i, tow in enumerate(rows["tow_s"]):
        north, rate, _ = pull_state(float(tow - series.TOW0), pull_s, distance)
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
    distance = case["distance"]
    pull_s = case["pull_s"]
    times = [
        0.0, 39.0, 45.0, series.PULL_START_S,
        series.PULL_START_S + 0.5 * pull_s,
        series.PULL_START_S + pull_s,
        case["duration"],
    ]
    lines = []
    for file_t in times:
        auth = auth_traj.at(series.WEEK, series.TOW0 + file_t)
        spoof = spoof_traj.at(series.WEEK, series.TOW0 + file_t)
        enu = ecef_to_enu(spoof["xyz"] - auth["xyz"], auth["lat"], auth["lon"])
        rate = spoof["vn"][1] - auth["vn"][1]
        expect, expect_rate, _ = pull_state(file_t, pull_s, distance)
        if abs(enu[1] - expect) > 0.05 or abs(enu[0]) > 0.05 or abs(enu[2]) > 0.05:
            raise RuntimeError("{} offset at {:.3f} s is {}".format(case["name"], file_t, enu))
        if abs(rate - expect_rate) > 0.05:
            raise RuntimeError("{} rate at {:.3f} s is {:.4f}".format(case["name"], file_t, rate))
        lines.append(
            "  t={:7.2f} s  东 {:+7.3f} m  北 {:+9.3f} m  天 {:+7.3f} m  北向速度 {:+7.3f} m/s".format(
                file_t, enu[0], enu[1], enu[2], rate
            )
        )
    return lines


_CTX = {}


def _render_second(second):
    case = _CTX["case"]
    model = case["model"]
    n = case["n"]
    start = second * int(series.FS)
    count_total = min(int(series.FS), n - start)
    block = int(series.BLOCK_S * series.FS)
    with series.CLEAN_BIN.open("rb") as handle:
        handle.seek(start * 4)
        clean = np.frombuffer(handle.read(count_total * 4), dtype="<i2").astype(np.int32)
    out = np.empty(count_total * 2, dtype="<i2")
    peak = 0
    for offset in range(0, count_total, block):
        count = min(block, count_total - offset)
        file_t = (start + offset) / series.FS
        tow = series.TOW0 + file_t
        spoof_iq, _, _ = model.render(tow, count, series.FS, series.PRNS)
        spoof_iq *= series.amplitude_scale(file_t, DB)
        spi = np.rint(np.real(spoof_iq) * GAIN).astype(np.int32)
        spq = np.rint(np.imag(spoof_iq) * GAIN).astype(np.int32)
        summed_i = np.clip(clean[offset * 2:offset * 2 + count * 2:2] + spi, -32768, 32767)
        summed_q = np.clip(clean[offset * 2 + 1:(offset + count) * 2:2] + spq, -32768, 32767)
        slot = out[offset * 2:(offset + count) * 2]
        slot[0::2] = summed_i.astype("<i2")
        slot[1::2] = summed_q.astype("<i2")
        peak = max(peak, int(np.max(np.abs(summed_i))), int(np.max(np.abs(summed_q))))
    with case["path"].open("r+b") as handle:
        handle.seek(start * 4)
        out.tofile(handle)
    return second, peak


def describe(case, peak, elapsed):
    distance = case["distance"]
    full_scale = 32767.0
    headroom = 20.0 * np.log10(full_scale / max(peak, 1.0))
    lines = [
        "混合中频：共用真实信号 + 北向位置牵引欺骗信号",
        "",
        "文件",
        "  路径: {}".format(case["path"]),
        "  真实信号: {}".format(series.CLEAN_BIN),
        "  命名: {}，速度 {:.1f} m/s，阶跃后功率优势 {:+.0f} dB，北向 {:.0f} m".format(
            case["name"], case["speed"], DB, distance
        ),
        "  格式: 复数基带，I/Q 交织 int16，小端",
        "  采样率: {:.0f} Hz".format(series.FS),
        "  中频: 0 Hz",
        "  时长: {:.3f} s".format(case["duration"]),
        "  样本数: {} 个复样本，{} 字节".format(case["n"], case["n"] * 4),
        "  量化增益: {:.6f}，与真实文件相同。真实信号直接取 clean.bin 中已量化的样本，再叠加欺骗样本。".format(GAIN),
        "  混合峰值: {} / 32767，余量 {:.2f} dB".format(peak, headroom),
        "",
        "真实轨迹",
        "  来源: {}".format(series.NAV_MAT),
        "  {:.1f} Hz 零相位低通。平滑轨迹: {}".format(series.SMOOTH_HZ, series.AUTH_TRAJ_PATH),
        "  相对原始解算的残差均方根 东 {:.1f} m，北 {:.1f} m，天 {:.1f} m，水平 95% {:.1f} m。".format(
            series.FIT["rms_e"], series.FIT["rms_n"], series.FIT["rms_u"], series.FIT["horiz_p95"]
        ),
        "",
        "时间与星历",
        "  GPS 周: {}".format(series.WEEK),
        "  文件起点 TOW: {:.6f} s".format(series.TOW0),
        "  星历: {}".format(series.NAV),
        "  欺骗轨迹: {}".format(case["traj"]),
        "  卫星 PRN: {}".format(", ".join(str(prn) for prn in series.PRNS)),
        "  噪声: 与 clean.bin 对应时段完全相同，混合文件不再另加噪声。",
        "  噪声种子（真实文件生成时）: {}".format(series.NOISE_SEED),
        "",
        "功率（相对同一颗真实卫星的幅度）",
        "  0–{:.0f} s: {:.1f} dB，幅度比 {:.6f}".format(
            series.LOW_UNTIL_S, series.LOW_DB, 10.0 ** (series.LOW_DB / 20.0)
        ),
        "  {:.0f} s 起阶跃为 {:+.1f} dB，幅度比 {:.6f}，此后保持到文件结束".format(
            series.LOW_UNTIL_S, DB, 10.0 ** (DB / 20.0)
        ),
        "  {:.0f}–{:.0f} s: 位置仍与真实轨迹重合，高功率保持 {:.0f} s".format(
            series.LOW_UNTIL_S, series.PULL_START_S, series.ALIGNED_HOLD_S
        ),
        "",
        "欺骗轨迹",
        "  先在平滑后的真实轨迹上加北向位移，写成欺骗轨迹，再按该轨迹渲染。",
        "  0–{:.0f} s: 与真实轨迹重合。".format(series.PULL_START_S),
        "  {:.3f}–{:.3f} s: 向北牵引 {:.0f} m，历时 {:.3f} s。".format(
            series.PULL_START_S, series.PULL_START_S + case["pull_s"], distance, case["pull_s"]
        ),
        "  平均牵引速度 {:.1f} m/s，峰值速度 {:.2f} m/s。".format(case["speed"], case["peak_v"]),
        "  加速度分四段，每段 {:.3f} s：0 → {:+.4f} → 0 → {:+.4f} → 0 m/s^2。".format(
            case["tau"], case["amax"], -case["amax"]
        ),
        "  前两段加速度线性增加再线性降低，后两段以相反符号制动，结束时相对速度回到 0。",
        "  {:.3f}–{:.3f} s: 北向误差保持 {:.0f} m，共 {:.0f} s。".format(
            series.PULL_START_S + case["pull_s"], case["duration"], distance, HOLD_S
        ),
        "",
        "轨迹核对（欺骗天线减真实天线）",
        *case["lines"],
        "",
        "生成耗时: {:.0f} s".format(elapsed),
        "",
    ]
    case["txt"].write_text("\n".join(lines), encoding="utf-8")


def main():
    for case in CASES:
        prepare_case(case)
    span, n_clean = series.navigation_extent()
    if max(case["duration"] for case in CASES) > span:
        raise RuntimeError("a scenario is longer than the clean navigation span")
    print("clean span {:.3f} s, {} samples".format(span, n_clean))
    rows = series.load_clean_rows(span)
    auth_traj = Trajectory(rows)
    if not auth_traj.covers(series.WEEK, series.TOW0, series.TOW0 + (n_clean - 1) / series.FS):
        raise RuntimeError("authentic trajectory does not cover the clean file")
    nav = read_rinex_nav(series.NAV)
    eph = select_ephemerides(nav, series.WEEK, series.TOW0, series.TOW0 + span)
    missing = [prn for prn in series.PRNS if prn not in eph]
    if missing:
        raise RuntimeError("missing ephemerides {}".format(missing))
    eph = {prn: eph[prn] for prn in series.PRNS}
    scene = series.scene_dict(clean_s=span + 50.0)
    for case in CASES:
        if case["n"] > n_clean:
            raise RuntimeError("{} is longer than clean.bin".format(case["name"]))
        rows_spoof = spoof_rows(rows, case["pull_s"], case["distance"])
        series._write_traj(case["traj"], rows_spoof)
        spoof_traj = Trajectory(rows_spoof)
        if not spoof_traj.covers(series.WEEK, series.TOW0, series.TOW0 + case["duration"]):
            raise RuntimeError("{} trajectory is short".format(case["name"]))
        case["lines"] = check_trajectory(auth_traj, spoof_traj, case)
        case["model"] = SignalModel(scene, spoof_traj, eph, nav["alpha"], nav["beta"])
        if sorted(case["model"].spoofed) != series.PRNS:
            raise RuntimeError("visible PRNs {}".format(sorted(case["model"].spoofed)))
        print("trajectory check passed:", case["name"])
    workers = min(16, max(1, mp.cpu_count() // 2))
    for case in CASES:
        with case["path"].open("wb") as handle:
            handle.truncate(case["n"] * 4)
        _CTX.update(case=case)
        n_seconds = int(np.ceil(case["n"] / series.FS))
        t0 = time.time()
        peak = 0
        with mp.get_context("fork").Pool(workers) as pool:
            for second, second_peak in pool.imap_unordered(_render_second, range(n_seconds)):
                peak = max(peak, second_peak)
                if second % 20 == 0 or second == n_seconds - 1:
                    print(
                        "{}  t={:6.1f}s  peak={}  elapsed={:.0f}s".format(
                            case["name"], second, peak, time.time() - t0
                        ),
                        flush=True,
                    )
        elapsed = time.time() - t0
        describe(case, peak, elapsed)
        print(
            "done {} in {:.0f}s, bytes {}".format(elapsed and case["name"], elapsed, case["path"].stat().st_size)
        )


if __name__ == "__main__":
    main()
