#!/usr/bin/env python3
"""Mixed IF for 30 m/s, +3 dB, north 1000 m on the current clean.bin.

The authentic samples are read back from clean.bin in the quantized int16
domain, so the mixture is exactly the stored real signal plus the rendered
spoof. Gain is fixed at the value used by the shared clean file.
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
from gps_sim_spoof.signal import SignalModel
from gps_sim_spoof.trajectory import Trajectory


OUT = ROOT / "if_data" / "v30_3dB_1000m"
BIN_PATH = OUT / "mixed.bin"
TXT_PATH = OUT / "mixed.txt"
TRAJ_PATH = OUT / "spoof_traj.csv"

GAIN = 23.058725
DB = 3.0
SPEED = 30.0
PULL_S = series.PULL_M / SPEED
DURATION_S = series.PULL_START_S + PULL_S + series.HOLD_S
N = int(round(DURATION_S * series.FS))


def _render_second(second):
    model = _CTX["model"]
    start = second * int(series.FS)
    count_total = min(int(series.FS), N - start)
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
        slot = slice(offset * 2, (offset + count) * 2)
        summed_i = np.clip(clean[offset * 2:offset * 2 + count * 2:2] + spi, -32768, 32767)
        summed_q = np.clip(clean[offset * 2 + 1:(offset + count) * 2:2] + spq, -32768, 32767)
        out[slot][0::2] = summed_i.astype("<i2")
        out[slot][1::2] = summed_q.astype("<i2")
        peak = max(peak, int(np.max(np.abs(summed_i))), int(np.max(np.abs(summed_q))))
    with BIN_PATH.open("r+b") as handle:
        handle.seek(start * 4)
        out.tofile(handle)
    return second, peak


_CTX = {}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    span, n_clean = series.navigation_extent()
    if DURATION_S > span:
        raise RuntimeError("scenario is longer than cleanDynamicNav")
    rows = series.load_clean_rows(span)
    auth_traj = Trajectory(rows)
    spoof_rows = series.spoof_rows_from(rows, PULL_S)
    series._write_traj(TRAJ_PATH, spoof_rows)
    spoof_traj = Trajectory(spoof_rows)
    nav = read_rinex_nav(series.NAV)
    eph = select_ephemerides(nav, series.WEEK, series.TOW0, series.TOW0 + span)
    missing = [prn for prn in series.PRNS if prn not in eph]
    if missing:
        raise RuntimeError("missing ephemerides {}".format(missing))
    eph = {prn: eph[prn] for prn in series.PRNS}
    scene = series.scene_dict(clean_s=span + 50.0)
    model = SignalModel(scene, spoof_traj, eph, nav["alpha"], nav["beta"])
    if sorted(model.spoofed) != series.PRNS:
        raise RuntimeError("visible PRNs {}".format(sorted(model.spoofed)))

    case = {
        "db": DB,
        "speed": SPEED,
        "pull_s": PULL_S,
        "tau": PULL_S / 4.0,
        "amax": series.PULL_M / (2.0 * (PULL_S / 4.0) ** 2),
        "peak_v": 2.0 * SPEED,
        "duration": DURATION_S,
        "n": N,
    }
    lines = series.check_trajectory(auth_traj, spoof_traj, case)
    print("trajectory check passed: v30_3dB_1000m")

    if n_clean < N:
        raise RuntimeError("clean.bin is shorter than {:.3f} s".format(DURATION_S))
    with BIN_PATH.open("wb") as handle:
        handle.truncate(N * 4)
    _CTX.update(model=model)
    workers = min(16, max(1, mp.cpu_count() // 2))
    n_seconds = int(np.ceil(N / series.FS))
    t0 = time.time()
    peak = 0
    with mp.get_context("fork").Pool(workers) as pool:
        for second, second_peak in pool.imap_unordered(_render_second, range(n_seconds)):
            peak = max(peak, second_peak)
            if second % 10 == 0 or second == n_seconds - 1:
                print("t={:6.1f}s  peak={}  elapsed={:.0f}s".format(second, peak, time.time() - t0), flush=True)
    elapsed = time.time() - t0

    full_scale = 32767.0
    headroom = 20.0 * np.log10(full_scale / max(peak, 1.0))
    text = "\n".join([
        "混合中频：共用真实信号 + 北向位置牵引欺骗信号",
        "",
        "文件",
        "  路径: {}".format(BIN_PATH),
        "  真实信号: {}".format(series.CLEAN_BIN),
        "  命名: v30_3dB_1000m，速度 30 m/s，阶跃后功率优势 +3 dB，北向 1000 m",
        "  格式: 复数基带，I/Q 交织 int16，小端",
        "  采样率: {:.0f} Hz".format(series.FS),
        "  中频: 0 Hz",
        "  时长: {:.3f} s".format(DURATION_S),
        "  样本数: {} 个复样本，{} 字节".format(N, N * 4),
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
        "  欺骗轨迹: {}".format(TRAJ_PATH),
        "  卫星 PRN: {}".format(", ".join(str(prn) for prn in series.PRNS)),
        "  噪声: 与 clean.bin 对应时段完全相同，混合文件不再另加噪声。",
        "  噪声种子（真实文件生成时）: {}".format(series.NOISE_SEED),
        "",
        "功率（相对同一颗真实卫星的幅度）",
        "  0–{:.0f} s: {:.1f} dB，幅度比 {:.6f}".format(series.LOW_UNTIL_S, series.LOW_DB, 10.0 ** (series.LOW_DB / 20.0)),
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
            series.PULL_START_S, series.PULL_START_S + PULL_S, series.PULL_M, PULL_S
        ),
        "  平均牵引速度 {:.1f} m/s，峰值速度 {:.2f} m/s。".format(SPEED, case["peak_v"]),
        "  加速度分四段，每段 {:.3f} s：0 → {:+.3f} → 0 → {:+.3f} → 0 m/s^2。".format(
            case["tau"], case["amax"], -case["amax"]
        ),
        "  前两段加速度线性增加再线性降低，后两段以相反符号制动，结束时相对速度回到 0。",
        "  {:.3f}–{:.3f} s: 北向误差保持 {:.0f} m，共 {:.0f} s。".format(
            series.PULL_START_S + PULL_S, DURATION_S, series.PULL_M, series.HOLD_S
        ),
        "",
        "轨迹核对（欺骗天线减真实天线）",
        *lines,
        "",
        "生成耗时: {:.0f} s".format(elapsed),
        "",
    ])
    TXT_PATH.write_text(text, encoding="utf-8")
    print("done in {:.0f}s, bytes {}".format(elapsed, BIN_PATH.stat().st_size))


if __name__ == "__main__":
    main()
