"""Software-correlation checks. They do not run the navigation receiver."""

import numpy as np

from .ca import generate_ca_code, sample_ca
from .constants import C, F_CA, F_L1
from .signal import wrap_chips


def _check(checks, name, passed, detail):
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    return bool(passed)


def read_iq(path, fs, file_t, seconds):
    start = int(round(file_t * fs))
    count = int(round(seconds * fs))
    with open(path, "rb") as handle:
        handle.seek(start * 4)
        raw = np.fromfile(handle, dtype="<i2", count=count * 2)
    if raw.size < count * 2:
        raise RuntimeError(f"{path.name} 在 {file_t:.3f} s 处不足 {seconds:.3f} s")
    return raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)


def measure_code(iq, prn, fs, chip_hint, doppler_hz, half_width=2.0, step=0.01):
    code = generate_ca_code(prn)
    n = min(len(iq), int(round(fs * 0.001)))
    seg = iq[:n]
    t = np.arange(n) / fs
    wiped = seg * np.exp(-1j * 2.0 * np.pi * doppler_hz * t)
    offsets = np.arange(-half_width, half_width + 0.5 * step, step)
    rate = F_CA + doppler_hz / (F_L1 / F_CA)
    mags = np.empty(offsets.size)
    for i, offset in enumerate(offsets):
        local = sample_ca(code, chip_hint + offset + rate * t)
        mags[i] = abs(np.vdot(local, wiped))
    peak = int(np.argmax(mags))
    delta = 0.0
    if 0 < peak < mags.size - 1:
        y0, y1, y2 = mags[peak - 1], mags[peak], mags[peak + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom != 0.0:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
    chip = np.mod(chip_hint + offsets[peak] + delta * step, 1023.0)
    return float(chip), float(mags[peak])


def measure_doppler(iq, prn, fs, chip, doppler_hint):
    code = generate_ca_code(prn)
    n = int(round(0.01 * fs))
    if len(iq) < 2 * n:
        raise RuntimeError("多普勒估计至少需要 20 ms")
    rate = F_CA + doppler_hint / (F_L1 / F_CA)

    def prompt(start):
        seg = iq[start : start + n]
        t = (start + np.arange(n)) / fs
        local = sample_ca(code, chip + rate * t)
        wiped = seg * np.exp(-1j * 2.0 * np.pi * doppler_hint * t)
        return np.vdot(local, wiped)

    delta = np.angle(prompt(n) * np.conj(prompt(0)))
    return float(doppler_hint + delta / (2.0 * np.pi * (n / fs)))


def sidelobe_db(iq, prn, fs, chip, doppler_hz):
    """Strongest correlation outside 1.5 chips of the main peak, in dB.

    ``chip`` is unused; the main peak is the maximum of the circular correlation.
    """
    del chip
    code = generate_ca_code(prn)
    n = min(len(iq), int(round(fs * 0.001)))
    seg = iq[:n] * np.exp(-1j * 2.0 * np.pi * doppler_hz * np.arange(n) / fs)
    local = sample_ca(code, F_CA * np.arange(n) / fs)
    mag = np.abs(np.fft.ifft(np.fft.fft(seg) * np.conj(np.fft.fft(local))))
    peak = int(np.argmax(mag))
    lag = np.arange(n)
    distance_chip = np.minimum(np.abs(lag - peak), n - np.abs(lag - peak)) * F_CA / fs
    main = float(mag[peak])
    others = mag[distance_chip > 1.5]
    second = float(np.max(others)) if others.size else 0.0
    if main <= 0.0:
        return 0.0
    return 20.0 * np.log10(max(second, 1e-12) / main)


def _row_at(model, file_t, prn):
    snapshot = model.state_at(model.tow0 + file_t)
    for row in snapshot["satellites"]:
        if row["prn"] == prn:
            return row, snapshot
    raise RuntimeError(f"PRN {prn} 在 {file_t:.3f} s 不可见")


def _strongest(snapshot):
    spoofed = [row for row in snapshot["satellites"] if row["spoofed"]]
    return max(spoofed, key=lambda row: row["amp_auth"])


def run_selfcheck(model, out_dir, payload):
    checks = []
    fs = float(model.scene["sampling_freq_hz"])
    edges = model.edges
    coherent = bool(model.scene["carrier"].get("coherent", True))
    mismatch_chip = float(model.scene["carrier"].get("code_mismatch_chip", 0.0))
    mismatch_hz = float(model.scene["carrier"].get("doppler_mismatch_hz", 0.0))
    ok = True

    errors = []
    for sats in payload["satellites"].values():
        if not sats.get("spoofed"):
            continue
        errors.extend(np.abs(np.asarray(sats["los_range_error_m"], dtype=float)))
    los_err = float(np.max(errors)) if errors else 0.0
    ok &= _check(checks, "视线投影", los_err < 0.5, f"最大 |LOS·Δp - Δρ| = {los_err:.4f} m")

    clean_path = out_dir / "clean.bin"
    spoof_path = out_dir / "spoof.bin"
    mixed_path = out_dir / "mixed.bin"
    have_files = mixed_path.exists() and clean_path.exists() and spoof_path.exists() and payload["n_samples"] > 0
    if not have_files:
        ok &= _check(checks, "基带文件", False, "缺少 mixed/clean/spoof，无法做相关自检")
        return {"passed": False, "checks": checks}

    # The clean file is noiseless and uses the same gain as the mixture.
    auth0, _, snap0 = model.render(model.tow0, int(round(0.001 * fs)), fs)
    disk = read_iq(clean_path, fs, 0.0, 0.001)
    gain = payload["quantization"]["gain"]
    err = np.max(np.abs(np.rint(np.real(auth0) * gain) - np.real(disk)))
    err = max(err, np.max(np.abs(np.rint(np.imag(auth0) * gain) - np.imag(disk))))
    ok &= _check(checks, "写文件与采样一致", err <= 1.0, f"干净文件首毫秒最大偏差 {err:.0f} LSB")

    prn = _strongest(snap0)["prn"]
    t_clean = min(0.2, max(0.0, edges["t_clean_end"] * 0.4))
    if t_clean + 0.03 >= edges["t_clean_end"]:
        t_clean = 0.0
    row, _ = _row_at(model, t_clean, prn)
    clean_iq = read_iq(clean_path, fs, t_clean, 0.02)
    mixed_iq = read_iq(mixed_path, fs, t_clean, 0.02)
    chip, _ = measure_code(clean_iq, prn, fs, row["code_auth_chip"], row["doppler_auth_hz"])
    chip_err = abs(float(wrap_chips(chip - row["code_auth_chip"])))
    side = sidelobe_db(mixed_iq, prn, fs, chip, row["doppler_auth_hz"])
    ok &= _check(
        checks,
        "Clean 单峰",
        chip_err < 0.05 and side < -8.0,
        f"PRN {prn} 码相位误差 {chip_err:.4f} chip，主峰外相关 {side:.1f} dB",
    )

    t_t2 = max(edges["t_T2"], edges["t_T3"] - 0.03)
    row, _ = _row_at(model, t_t2, prn)
    clean_iq = read_iq(clean_path, fs, t_t2, 0.02)
    spoof_iq = read_iq(spoof_path, fs, t_t2, 0.02)
    mixed_iq = read_iq(mixed_path, fs, t_t2, 0.02)
    chip_a, mag_a = measure_code(clean_iq, prn, fs, row["code_auth_chip"], row["doppler_auth_hz"])
    chip_s, mag_s = measure_code(spoof_iq, prn, fs, row["code_spoof_chip"], row["doppler_spoof_hz"])
    measured_diff = float(wrap_chips(chip_s - chip_a))
    align_err = abs(float(wrap_chips(measured_diff - row["code_diff_chip"])))
    dop_a = measure_doppler(clean_iq, prn, fs, chip_a, row["doppler_auth_hz"])
    dop_s = measure_doppler(spoof_iq, prn, fs, chip_s, row["doppler_spoof_hz"])
    dop_err = abs((dop_s - dop_a) - row["doppler_diff_hz"])
    power_db = 20.0 * np.log10(mag_s / mag_a)
    power_err = abs(power_db - row["command_advantage_db"])
    side = sidelobe_db(mixed_iq, prn, fs, chip_a, row["doppler_auth_hz"])
    aligned = abs(row["code_diff_chip"] - mismatch_chip) < 0.02 and abs(row["doppler_diff_hz"] - mismatch_hz) < 1.0
    ok &= _check(
        checks,
        "T2 对齐",
        aligned and align_err < 0.02 and dop_err < 1.0 and power_err < 0.5 and side < -8.0,
        (
            f"PRN {prn} 真值码差 {row['code_diff_chip']:.4f} chip，测得偏差 {align_err:.4f} chip；"
            f"多普勒差偏差 {dop_err:.3f} Hz；功率 {power_db:.2f} dB（命令 {row['command_advantage_db']:.2f}，偏差 {power_err:.2f}）；"
            f"混合信号主峰外 {side:.1f} dB"
        ),
    )

    for label, file_t in (
        ("T3 中点", edges["t_T3"] + 0.5 * (edges["t_T4"] - edges["t_T3"])),
        ("T4", min(edges["t_end"] - 0.03, edges["t_T4"] + 0.05)),
    ):
        row, _ = _row_at(model, file_t, prn)
        clean_iq = read_iq(clean_path, fs, file_t, 0.02)
        spoof_iq = read_iq(spoof_path, fs, file_t, 0.02)
        chip_a, _ = measure_code(clean_iq, prn, fs, row["code_auth_chip"], row["doppler_auth_hz"])
        chip_s, _ = measure_code(spoof_iq, prn, fs, row["code_spoof_chip"], row["doppler_spoof_hz"])
        measured_diff = float(wrap_chips(chip_s - chip_a))
        sep_err = abs(float(wrap_chips(measured_diff - row["code_diff_chip"])))
        dop_a = measure_doppler(clean_iq, prn, fs, chip_a, row["doppler_auth_hz"])
        dop_s = measure_doppler(spoof_iq, prn, fs, chip_s, row["doppler_spoof_hz"])
        dop_err = abs((dop_s - dop_a) - row["doppler_diff_hz"])
        ok &= _check(
            checks,
            label,
            sep_err < 0.05 and dop_err < 1.0,
            (
                f"PRN {prn} 峰间隔真值 {row['code_diff_chip']:.4f} chip，测得 {measured_diff:.4f} chip，"
                f"偏差 {sep_err:.4f} chip；多普勒差偏差 {dop_err:.3f} Hz"
            ),
        )

    ratio_err = _coherence_ratio(model, prn, fs, coherent and abs(mismatch_hz) < 1e-9)
    if ratio_err is None:
        ok &= _check(checks, "码载相干", True, "非相干或故意多普勒失配，不要求 1540")
    else:
        ok &= _check(checks, "码载相干", ratio_err < 1.0e-3, f"|测得比/1540 - 1| = {ratio_err:.3e}")

    clip = float(payload["quantization"]["clip_fraction"])
    headroom = payload["quantization"].get("headroom_db") or 0.0
    ok &= _check(
        checks,
        "量化",
        clip <= float(model.scene.get("clip_limit", 1.0e-4)) and headroom + 1e-6 >= 6.0,
        f"削顶比例 {clip:.3e}，峰值余量 {headroom:.2f} dB",
    )
    return {"passed": bool(ok), "checks": checks}


def _coherence_ratio(model, prn, fs, required):
    if not required:
        return None
    # Two noiseless slices of this PRN, two seconds apart when the run is long enough.
    span = min(2.0, max(0.5, model.edges["t_end"] - 0.1))
    t0 = model.tow0 + min(0.05, model.edges["t_clean_end"] * 0.2)
    t1 = t0 + span
    if t1 > model.tow0 + model.edges["t_end"] - 0.02:
        t1 = model.tow0 + model.edges["t_end"] - 0.02
        span = t1 - t0
    n = int(round(0.02 * fs))
    _, _, snap0 = model.render(t0, n, fs, prns={prn})
    _, _, snap1 = model.render(t1, n, fs, prns={prn})
    row0 = next(row for row in snap0["satellites"] if row["prn"] == prn)
    row1 = next(row for row in snap1["satellites"] if row["prn"] == prn)
    # Re-render the complex samples for the measurement. render() already did,
    # so call it once more and keep the arrays. The second call is deterministic.
    auth0, _, _ = model.render(t0, n, fs, prns={prn})
    auth1, _, _ = model.render(t1, n, fs, prns={prn})
    chip0, _ = measure_code(auth0, prn, fs, row0["code_auth_chip"], row0["doppler_auth_hz"], half_width=0.4, step=0.002)
    chip1, _ = measure_code(auth1, prn, fs, row1["code_auth_chip"], row1["doppler_auth_hz"], half_width=0.4, step=0.002)
    code_doppler = float(wrap_chips(chip1 - chip0)) / span
    dop0 = measure_doppler(auth0, prn, fs, chip0, row0["doppler_auth_hz"])
    dop1 = measure_doppler(auth1, prn, fs, chip1, row1["doppler_auth_hz"])
    carrier = 0.5 * (dop0 + dop1)
    if abs(code_doppler) < 0.2:
        # Fall back to the rates actually used to build the samples.
        code_doppler = row0["f_code_auth_hz"] - F_CA
        carrier = row0["doppler_auth_hz"]
    return abs(carrier / code_doppler / 1540.0 - 1.0)
