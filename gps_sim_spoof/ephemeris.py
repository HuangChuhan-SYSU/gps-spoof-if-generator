"""Broadcast ephemeris, RINEX NAV, and the delays shared by both signals."""

import re
from datetime import datetime, timedelta

import numpy as np

from .constants import C, F_REL, GPS_PI, HALF_WEEK, MU, OMEGA_E, WEEK_S
from .geodesy import azimuth_elevation, ecef_to_llh, llh_to_ecef

_FLOAT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)[EeDd][+-]?\d+")


def check_t(time_s):
    if time_s > HALF_WEEK:
        return time_s - 2.0 * HALF_WEEK
    if time_s < -HALF_WEEK:
        return time_s + 2.0 * HALF_WEEK
    return time_s


def empty_ephemeris(prn):
    return {
        "PRN": int(prn),
        "weekNumber": 0.0,
        "accuracy": 0.0,
        "health": 0.0,
        "T_GD": 0.0,
        "IODC": 0.0,
        "t_oc": 0.0,
        "a_f2": 0.0,
        "a_f1": 0.0,
        "a_f0": 0.0,
        "IODE_sf2": 0.0,
        "IODE_sf3": 0.0,
        "C_rs": 0.0,
        "deltan": 0.0,
        "M_0": 0.0,
        "C_uc": 0.0,
        "e": 0.0,
        "C_us": 0.0,
        "sqrtA": 0.0,
        "t_oe": 0.0,
        "C_ic": 0.0,
        "omega_0": 0.0,
        "C_is": 0.0,
        "i_0": 0.0,
        "C_rc": 0.0,
        "omega": 0.0,
        "omegaDot": 0.0,
        "iDot": 0.0,
        "TOW": 0.0,
        "valid": False,
    }


def satellite_state(transmit_time, eph):
    """ECEF position, velocity, clock and clock drift. Matches ``satpos.m``."""
    dt = check_t(transmit_time - eph["t_oc"])
    clk = (eph["a_f2"] * dt + eph["a_f1"]) * dt + eph["a_f0"] - eph["T_GD"]
    time = transmit_time - clk
    a = eph["sqrtA"] ** 2
    tk = check_t(time - eph["t_oe"])
    n = np.sqrt(MU / a ** 3) + eph["deltan"]
    mean = np.mod(eph["M_0"] + n * tk, 2.0 * GPS_PI)
    ecc_anom = mean
    for _ in range(12):
        ecc_anom = mean + eph["e"] * np.sin(ecc_anom)
    dtr = F_REL * eph["e"] * eph["sqrtA"] * np.sin(ecc_anom)
    clk += dtr
    nu = np.arctan2(
        np.sqrt(1.0 - eph["e"] ** 2) * np.sin(ecc_anom),
        np.cos(ecc_anom) - eph["e"],
    )
    phi = np.mod(nu + eph["omega"], 2.0 * GPS_PI)
    s2, c2 = np.sin(2.0 * phi), np.cos(2.0 * phi)
    u = phi + eph["C_uc"] * c2 + eph["C_us"] * s2
    r = a * (1.0 - eph["e"] * np.cos(ecc_anom)) + eph["C_rc"] * c2 + eph["C_rs"] * s2
    inc = eph["i_0"] + eph["iDot"] * tk + eph["C_ic"] * c2 + eph["C_is"] * s2
    xk1 = r * np.cos(u)
    yk1 = r * np.sin(u)
    omega = np.mod(
        eph["omega_0"] + (eph["omegaDot"] - OMEGA_E) * tk - OMEGA_E * eph["t_oe"],
        2.0 * GPS_PI,
    )
    x = xk1 * np.cos(omega) - yk1 * np.cos(inc) * np.sin(omega)
    y = xk1 * np.sin(omega) + yk1 * np.cos(inc) * np.cos(omega)
    z = yk1 * np.sin(inc)
    e_dot = n / (1.0 - eph["e"] * np.cos(ecc_anom))
    phi_dot = np.sqrt(1.0 - eph["e"] ** 2) * e_dot / (1.0 - eph["e"] * np.cos(ecc_anom))
    u_dot = phi_dot * (1.0 + 2.0 * (eph["C_us"] * c2 - eph["C_uc"] * s2))
    r_dot = a * eph["e"] * e_dot * np.sin(ecc_anom) + 2.0 * phi_dot * (
        eph["C_rs"] * c2 - eph["C_rc"] * s2
    )
    i_dot = eph["iDot"] + 2.0 * phi_dot * (eph["C_is"] * c2 - eph["C_ic"] * s2)
    omega_dot = eph["omegaDot"] - OMEGA_E
    xk1_dot = r_dot * np.cos(u) - r * u_dot * np.sin(u)
    yk1_dot = r_dot * np.sin(u) + r * u_dot * np.cos(u)
    vx = -yk1 * omega_dot - (yk1_dot * np.cos(inc) - z * i_dot) * np.sin(omega) + xk1_dot * np.cos(omega)
    vy = xk1 * omega_dot + (yk1_dot * np.cos(inc) - z * i_dot) * np.cos(omega) + xk1_dot * np.sin(omega)
    vz = yk1_dot * np.sin(inc) + yk1 * i_dot * np.cos(inc)
    clk_drift = eph["a_f1"] + 2.0 * eph["a_f2"] * dt + F_REL * eph["e"] * eph["sqrtA"] * np.cos(ecc_anom) * e_dot
    return (
        np.array([x, y, z], dtype=np.float64),
        np.array([vx, vy, vz], dtype=np.float64),
        float(clk),
        float(clk_drift),
    )


def earth_rotate(sat_xyz, travel_s):
    """Z rotation used by the receiver's ``e_r_corr``."""
    th = OMEGA_E * travel_s
    c, s = np.cos(th), np.sin(th)
    x, y, z = sat_xyz
    return np.array([c * x + s * y, -s * x + c * y, z], dtype=np.float64)


def _rotated_range(user_xyz, transmit_time, eph):
    pos, _, _, _ = satellite_state(transmit_time, eph)
    rho = np.linalg.norm(pos - user_xyz)
    tau = rho / C
    for _ in range(2):
        rho = np.linalg.norm(earth_rotate(pos, tau) - user_xyz)
        tau = rho / C
    return float(rho)


def geometric_range(user_xyz, user_vel, transmit_time, eph):
    """Range after Earth rotation, and its rate including user motion."""
    user_xyz = np.asarray(user_xyz, dtype=np.float64)
    user_vel = np.asarray(user_vel, dtype=np.float64)
    pos, vel, clk, clk_drift = satellite_state(transmit_time, eph)
    rho = np.linalg.norm(pos - user_xyz)
    tau = rho / C
    sat_rx = pos
    for _ in range(3):
        sat_rx = earth_rotate(pos, tau)
        rho = np.linalg.norm(sat_rx - user_xyz)
        tau = rho / C
    dt = 1.0e-3
    rho_p = _rotated_range(user_xyz + user_vel * dt, transmit_time + dt, eph)
    rho_m = _rotated_range(user_xyz - user_vel * dt, transmit_time - dt, eph)
    los = (user_xyz - sat_rx) / rho
    return {
        "range_m": float(rho),
        "range_rate_mps": float((rho_p - rho_m) / (2.0 * dt)),
        "sat_xyz": sat_rx,
        "sat_vel": vel,
        "sat_clk_s": float(clk),
        "sat_clk_rate": float(clk_drift),
        "los_ecef": los,
        "tau_s": float(tau),
    }


def ionospheric_delay_m(tow_s, lat_rad, lon_rad, az_rad, el_rad, alpha, beta):
    """Klobuchar slant delay. Callers apply this once and share it."""
    if el_rad <= 0.0:
        return 0.0
    el = el_rad / np.pi
    psi = 0.0137 / (el + 0.11) - 0.022
    phi_i = np.clip(lat_rad / np.pi + psi * np.cos(az_rad), -0.416, 0.416)
    lambda_i = lon_rad / np.pi + psi * np.sin(az_rad) / np.cos(phi_i * np.pi)
    phi_m = phi_i + 0.064 * np.cos((lambda_i - 1.617) * np.pi)
    local = (43200.0 * lambda_i + tow_s) % 86400.0
    amp = alpha[0] + phi_m * (alpha[1] + phi_m * (alpha[2] + phi_m * alpha[3]))
    per = beta[0] + phi_m * (beta[1] + phi_m * (beta[2] + phi_m * beta[3]))
    amp = max(float(amp), 0.0)
    per = max(float(per), 72000.0)
    x = 2.0 * np.pi * (local - 50400.0) / per
    if abs(x) < 1.57:
        delay = 5.0e-9 + amp * (1.0 - x * x / 2.0 + x ** 4 / 24.0)
    else:
        delay = 5.0e-9
    slant = 1.0 + 16.0 * (0.53 - el) ** 3
    return float(C * slant * delay)


def tropospheric_delay_m(el_rad, h_m):
    if el_rad <= np.deg2rad(2.0):
        return 0.0
    return float(2.47 * np.exp(-h_m / 7500.0) / np.sin(el_rad))


def propagation_delays_m(tow_s, user_xyz, sat_xyz, alpha, beta):
    lat, lon, h = ecef_to_llh(user_xyz)
    az, el = azimuth_elevation(user_xyz, sat_xyz)
    iono = ionospheric_delay_m(tow_s, lat, lon, az, el, alpha, beta)
    tropo = tropospheric_delay_m(el, h)
    return iono, tropo, az, el


def gpst_to_datetime(week, tow):
    return datetime(1980, 1, 6) + timedelta(seconds=float(week) * WEEK_S + float(tow))


def datetime_to_gpst(moment):
    total = (moment - datetime(1980, 1, 6)).total_seconds()
    week = int(np.floor(total / WEEK_S))
    tow = total - week * WEEK_S
    return week, tow


def _floats(line):
    return [float(item.replace("D", "E").replace("d", "E")) for item in _FLOAT_RE.findall(line)]


def read_rinex_nav(path):
    """Read GPS ephemerides from RINEX 2 or RINEX 3."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    version = float(lines[0][:9])
    alpha = np.zeros(4)
    beta = np.zeros(4)
    body = 0
    for i, line in enumerate(lines):
        label = line[60:] if len(line) > 60 else ""
        if "ION ALPHA" in label or ("IONOSPHERIC CORR" in label and "GPSA" in line):
            alpha = np.array(_floats(line)[:4])
        elif "ION BETA" in label or ("IONOSPHERIC CORR" in label and "GPSB" in line):
            beta = np.array(_floats(line)[:4])
        if "END OF HEADER" in line:
            body = i + 1
            break
    ephemerides = []
    i = body
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        system = "G"
        if line[0].isalpha():
            system = line[0]
            if system != "G":
                i += 8
                continue
        if i + 7 >= len(lines):
            break
        rows = lines[i : i + 8]
        ephemerides.append(_record_from_rows(rows, rinex3=version >= 3.0 or line[0].isalpha()))
        i += 8
    return {"version": version, "alpha": alpha, "beta": beta, "ephemerides": ephemerides}


def _record_from_rows(rows, rinex3):
    head = rows[0]
    match = _FLOAT_RE.search(head)
    epoch_text = head[: match.start()] if match else head[:24]
    integers = [int(item) for item in re.findall(r"\d+", epoch_text)]
    second_match = re.search(r"(\d+\.\d+)", epoch_text)
    second = float(second_match.group(1)) if second_match else 0.0
    if rinex3 and head[0].isalpha():
        prn = int(head[1:3])
        year, month, day, hour, minute = integers[0], integers[1], integers[2], integers[3], integers[4]
    else:
        prn = integers[0]
        year = integers[1]
        year += 2000 if year < 80 else 1900
        month, day, hour, minute = integers[2], integers[3], integers[4], integers[5]
    clocks = _floats(head)
    rows_f = [_floats(row) for row in rows[1:]]
    eph = empty_ephemeris(prn)
    eph.update(
        {
            "a_f0": clocks[0] if clocks else 0.0,
            "a_f1": clocks[1] if len(clocks) > 1 else 0.0,
            "a_f2": clocks[2] if len(clocks) > 2 else 0.0,
            "IODE_sf2": rows_f[0][0],
            "C_rs": rows_f[0][1],
            "deltan": rows_f[0][2],
            "M_0": rows_f[0][3],
            "C_uc": rows_f[1][0],
            "e": rows_f[1][1],
            "C_us": rows_f[1][2],
            "sqrtA": rows_f[1][3],
            "t_oe": rows_f[2][0],
            "C_ic": rows_f[2][1],
            "omega_0": rows_f[2][2],
            "C_is": rows_f[2][3],
            "i_0": rows_f[3][0],
            "C_rc": rows_f[3][1],
            "omega": rows_f[3][2],
            "omegaDot": rows_f[3][3],
            "iDot": rows_f[4][0],
            "weekNumber": rows_f[4][2],
            "accuracy": rows_f[5][0],
            "health": rows_f[5][1],
            "T_GD": rows_f[5][2],
            "IODC": rows_f[5][3],
            "IODE_sf3": rows_f[5][3],
            "valid": True,
        }
    )
    # RINEX stores IODE in the first field of the orbit block. The 8 LSBs of
    # IODC must equal that IODE or a receiver will reject the ephemeris set.
    eph["IODE_sf3"] = eph["IODE_sf2"]
    iode = int(eph["IODE_sf2"]) & 0xFF
    iodc = int(eph["IODC"])
    if (iodc & 0xFF) != iode:
        eph["IODC"] = float((iodc & ~0xFF) | iode)
    week = int(eph["weekNumber"])
    moment = datetime(year, month, day, hour, minute, int(second))
    _, toc = datetime_to_gpst(moment)
    # The week in the record is the GPS week; rebase toc into that week.
    eph["t_oc"] = float(toc)
    eph["TOW"] = float(eph["t_oe"])
    return eph


def select_ephemerides(nav, week, tow_start, tow_end):
    mid = 0.5 * (tow_start + tow_end)
    chosen = {}
    for eph in nav["ephemerides"]:
        file_week = int(eph["weekNumber"])
        if file_week % 1024 != int(week) % 1024 and file_week != int(week):
            continue
        prn = int(eph["PRN"])
        gap = abs(check_t(mid - eph["t_oe"]))
        if prn not in chosen or gap < chosen[prn][0]:
            chosen[prn] = (gap, eph)
    if not chosen:
        raise ValueError(f"导航文件没有覆盖 GPS 周 {week} 的星历")
    return {prn: item[1] for prn, item in chosen.items()}


def write_rinex_nav(path, ephemerides, week, alpha, beta):
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    lines = [
        f"{2.11:9.2f}           N: GPS NAV DATA                         RINEX VERSION / TYPE\n",
        "gps-sim-spoof                          OFFLINE                 PGM / RUN BY / DATE\n",
        "  " + "".join(f"{v:12.4E}" for v in alpha) + "          ION ALPHA           \n",
        "  " + "".join(f"{v:12.4E}" for v in beta) + "          ION BETA            \n",
        "                                                            END OF HEADER       \n",
    ]
    for eph in ephemerides:
        moment = gpst_to_datetime(week, eph["t_oc"])
        lines.append(
            f"{int(eph['PRN']):2d} {moment.year % 100:02d} {moment.month:2d} {moment.day:2d} "
            f"{moment.hour:2d} {moment.minute:2d}{moment.second:5.1f}"
            f"{eph['a_f0']:19.12E}{eph['a_f1']:19.12E}{eph['a_f2']:19.12E}\n"
        )
        rows = [
            (eph["IODE_sf2"], eph["C_rs"], eph["deltan"], eph["M_0"]),
            (eph["C_uc"], eph["e"], eph["C_us"], eph["sqrtA"]),
            (eph["t_oe"], eph["C_ic"], eph["omega_0"], eph["C_is"]),
            (eph["i_0"], eph["C_rc"], eph["omega"], eph["omegaDot"]),
            (eph["iDot"], 0.0, float(week), 0.0),
            (eph["accuracy"], eph["health"], eph["T_GD"], eph["IODC"]),
            (eph["t_oe"], 0.0, 0.0, 0.0),
        ]
        for row in rows:
            lines.append("   " + "".join(f"{float(v):19.12E}" for v in row) + "\n")
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.writelines(lines)


def build_visible_constellation(lat_deg, lon_deg, h_m, week, tow, n_sat=6, mask_deg=10.0):
    """Place GPS-like orbits so ``n_sat`` satellites are above the mask."""
    user = llh_to_ecef(np.deg2rad(lat_deg), np.deg2rad(lon_deg), h_m)
    sqrt_a = float(np.round(5153.6552625 / 2.0 ** -19) * 2.0 ** -19)
    candidates = []
    for plane in range(12):
        omega0 = 2.0 * np.pi * plane / 12.0
        for slot in range(36):
            eph = empty_ephemeris(0)
            eph.update(
                {
                    "weekNumber": float(week),
                    "sqrtA": sqrt_a,
                    "e": 0.001,
                    "i_0": np.deg2rad(55.0),
                    "omega_0": float(omega0),
                    "omega": np.deg2rad(15.0 * (plane % 4)),
                    "M_0": 2.0 * np.pi * slot / 36.0,
                    "t_oe": float(tow),
                    "t_oc": float(tow),
                    "omegaDot": -8.0e-9,
                    "valid": True,
                    "IODE_sf2": 1.0,
                    "IODE_sf3": 1.0,
                    "IODC": 1.0,
                }
            )
            pos, _, _, _ = satellite_state(tow, eph)
            az, el = azimuth_elevation(user, pos)
            if el >= np.deg2rad(mask_deg):
                candidates.append((el, az, eph))
    if len(candidates) < n_sat:
        raise RuntimeError("可见星不足，无法构成演示星座")
    chosen = []
    pool = sorted(candidates, key=lambda item: -item[0])
    while pool and len(chosen) < n_sat:
        if not chosen:
            best = pool[0]
        else:
            def separation(item):
                return min(
                    abs(np.arctan2(np.sin(item[1] - old[1]), np.cos(item[1] - old[1])))
                    for old in chosen
                )
            best = max(pool, key=separation)
        chosen.append(best)
        pool = [item for item in pool if item is not best]
    ephemerides = []
    for prn, (_, _, eph) in enumerate(chosen, start=1):
        eph = dict(eph)
        eph["PRN"] = prn
        ephemerides.append(eph)
    alpha = np.array([1.2e-8, 0.0, -6.0e-8, 6.0e-8])
    beta = np.array([9.0e4, 0.0, -2.0e5, 2.0e5])
    return ephemerides, alpha, beta
