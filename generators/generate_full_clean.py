#!/usr/bin/env python3
"""Extend the shared clean IF through the last cleanDynamicNav epoch.

The first 200 s already on disk stay untouched. Later spoof files can be
added to a time slice of this file; both sides use the same quantization gain.
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_series as series

from gps_sim_spoof.ephemeris import read_rinex_nav, select_ephemerides
from gps_sim_spoof.quantize import target_peak
from gps_sim_spoof.signal import SignalModel
from gps_sim_spoof.trajectory import Trajectory


def full_sample_count():
    nav = loadmat(str(series.NAV_MAT), squeeze_me=True, struct_as_record=False)["navSolutions"]
    rx = np.asarray(nav.rxTime, dtype=np.float64)
    span = float(rx[-1] - rx[0])
    # Last complex sample stays inside the final navigation epoch.
    n = int(np.floor(span * series.FS))
    return span, n


def main():
    span, n_full = full_sample_count()
    existing = series.CLEAN_BIN.stat().st_size // 4
    if existing > n_full:
        raise RuntimeError("existing clean.bin is longer than the navigation span")
    if existing % int(series.FS) != 0:
        raise RuntimeError("existing clean.bin does not end on a one-second boundary")
    series.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = series.load_clean_rows(span)
    auth_traj = Trajectory(rows)
    if not auth_traj.covers(series.WEEK, series.TOW0, series.TOW0 + (n_full - 1) / series.FS):
        raise RuntimeError("trajectory does not cover the last sample")
    nav = read_rinex_nav(series.NAV)
    eph = select_ephemerides(nav, series.WEEK, series.TOW0, series.TOW0 + span)
    missing = [prn for prn in series.PRNS if prn not in eph]
    if missing:
        raise RuntimeError("missing ephemerides {}".format(missing))
    eph = {prn: eph[prn] for prn in series.PRNS}
    # Keep the internal spoof channel off for the whole file, and keep nav bits past the end.
    scene = series.scene_dict(clean_s=span + 50.0)
    auth = SignalModel(scene, auth_traj, eph, nav["alpha"], nav["beta"])
    if sorted(auth.spoofed) != series.PRNS:
        raise RuntimeError("visible PRNs {}".format(sorted(auth.spoofed)))
    max_db = max(case["db"] for case in series.CASES)
    gain = target_peak(series.HEADROOM_DB) / (auth.peak_bound(series.FS) * (1.0 + 10.0 ** (max_db / 20.0)))
    sigma = np.sqrt(series.FS / (2.0 * auth.cn0_hz))
    print("span {:.6f} s, samples {}, gain {:.6f}, extend from sample {}".format(span, n_full, gain, existing))
    with series.CLEAN_BIN.open("r+b") as handle:
        handle.truncate(n_full * 4)
    series._CTX.update(auth=auth, cases=[], gain=gain, sigma=sigma, n_clean=n_full)
    first_second = existing // int(series.FS)
    n_seconds = int(np.ceil(n_full / series.FS))
    workers = min(16, max(1, mp.cpu_count() // 2))
    t0 = time.time()
    peak = 0.0
    with mp.get_context("fork").Pool(workers) as pool:
        for second, second_peak, _mixed in pool.imap_unordered(
            series._render_second, range(first_second, n_seconds)
        ):
            peak = max(peak, second_peak)
            if second % 10 == 0 or second == n_seconds - 1:
                print("t={:6.1f}s  peak={:.0f}  elapsed={:.0f}s".format(second, peak, time.time() - t0), flush=True)
    elapsed = time.time() - t0
    headroom = 20.0 * np.log10(32767.0 / max(peak, 1.0))
    text = "\n".join([
        "真实中频：由 cleanDynamicNav 全部解算历元生成，供后续截取后与欺骗信号混合",
        "",
        "路径: {}".format(series.CLEAN_BIN),
        "格式: 复数基带，I/Q 交织 int16，小端",
        "采样率: {:.0f} Hz".format(series.FS),
        "中频: 0 Hz",
        "时长: {:.6f} s".format(n_full / series.FS),
        "样本数: {} 个复样本，{} 字节".format(n_full, n_full * 4),
        "解算历元: 4098 个，间隔 0.1 s，第一条到最后一条 {:.6f} s".format(span),
        "GPS 周: {}".format(series.WEEK),
        "文件起点 TOW: {:.6f} s，对应 cleanDynamicNav 第一条解算历元".format(series.TOW0),
        "轨迹: {}".format(series.AUTH_TRAJ_PATH),
        "来源: {}".format(series.NAV_MAT),
        "平滑: {:.1f} Hz 零相位低通，相对原始解算的残差均方根 东 {:.1f} m，北 {:.1f} m，天 {:.1f} m，水平 95% {:.1f} m".format(
            series.SMOOTH_HZ, series.FIT["rms_e"], series.FIT["rms_n"], series.FIT["rms_u"], series.FIT["horiz_p95"]
        ),
        "前 {:.0f} s 与原先那份真实中频相同，本次只补上后面的时段。".format(existing / series.FS),
        "量化增益: {:.6f}。后续欺骗中频使用同一增益、不要再加噪声。".format(gain),
        "截取 t0 到 t1 秒：样本从 round(t0*fs) 到 round(t1*fs)，字节偏移是样本数乘 4。",
        "混合时把截取段和同时段的欺骗中频逐样本相加。对齐高功率时两者同相，幅度会直接相加。",
        "本次补齐段峰值: {:.0f} / 32767，余量 {:.2f} dB".format(peak, headroom),
        "已有混合文件 v30_6dB_1000m、v30_12dB_1000m 用前 133.333 s，v10_3dB_1000m 用前 200.000 s。",
        "生成耗时: {:.0f} s".format(elapsed),
        "",
    ])
    series.CLEAN_TXT.write_text(text, encoding="utf-8")
    print("done in {:.0f}s, bytes {}".format(elapsed, series.CLEAN_BIN.stat().st_size))


if __name__ == "__main__":
    main()
