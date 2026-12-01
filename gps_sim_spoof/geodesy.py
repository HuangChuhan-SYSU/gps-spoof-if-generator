"""WGS84, ENU and the PSINS attitude convention used by the receiver."""

import numpy as np

from .constants import E2, FLATTENING, G0, OMEGA_E, RE


def llh_to_ecef(lat_rad, lon_rad, h_m):
    s_b, c_b = np.sin(lat_rad), np.cos(lat_rad)
    s_l, c_l = np.sin(lon_rad), np.cos(lon_rad)
    n = RE / np.sqrt(1.0 - E2 * s_b * s_b)
    x = (n + h_m) * c_b * c_l
    y = (n + h_m) * c_b * s_l
    z = (n * (1.0 - E2) + h_m) * s_b
    return np.array([x, y, z], dtype=np.float64)


def ecef_to_llh(xyz):
    x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - E2))
    for _ in range(8):
        s_b = np.sin(lat)
        n = RE / np.sqrt(1.0 - E2 * s_b * s_b)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - E2 * n / (n + h)))
    s_b = np.sin(lat)
    n = RE / np.sqrt(1.0 - E2 * s_b * s_b)
    h = p / np.cos(lat) - n
    return np.array([lat, lon, h], dtype=np.float64)


def ecef_from_enu_matrix(lat_rad, lon_rad):
    """Columns are east, north, up expressed in ECEF (PSINS ``Cen``)."""
    s_b, c_b = np.sin(lat_rad), np.cos(lat_rad)
    s_l, c_l = np.sin(lon_rad), np.cos(lon_rad)
    return np.array(
        [
            [-s_l, -s_b * c_l, c_b * c_l],
            [c_l, -s_b * s_l, c_b * s_l],
            [0.0, c_b, s_b],
        ],
        dtype=np.float64,
    )


def enu_to_ecef(d_enu, lat_rad, lon_rad):
    return ecef_from_enu_matrix(lat_rad, lon_rad) @ np.asarray(d_enu, dtype=np.float64)


def ecef_to_enu(d_ecef, lat_rad, lon_rad):
    return ecef_from_enu_matrix(lat_rad, lon_rad).T @ np.asarray(d_ecef, dtype=np.float64)


def azimuth_elevation(user_xyz, sat_xyz):
    """Azimuth from north toward east, elevation, both in radians."""
    llh = ecef_to_llh(user_xyz)
    d_enu = ecef_to_enu(np.asarray(sat_xyz) - np.asarray(user_xyz), llh[0], llh[1])
    east, north, up = d_enu
    horiz = np.hypot(east, north)
    az = np.arctan2(east, north)
    el = np.arctan2(up, horiz) if horiz > 0.0 else (np.pi / 2.0 if up >= 0 else -np.pi / 2.0)
    return float(az), float(el)


def direction_enu(azimuth_deg, elevation_deg):
    """Unit offset. Azimuth 90 deg and elevation 0 is due east."""
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    return np.array(
        [
            np.sin(az) * np.cos(el),
            np.cos(az) * np.cos(el),
            np.sin(el),
        ],
        dtype=np.float64,
    )


def cnb_from_att(pitch_rad, roll_rad, yaw_rad):
    """PSINS ``a2mat``: Cnb maps body vectors into the ENU navigation frame."""
    si, sj, sk = np.sin(pitch_rad), np.sin(roll_rad), np.sin(yaw_rad)
    ci, cj, ck = np.cos(pitch_rad), np.cos(roll_rad), np.cos(yaw_rad)
    return np.array(
        [
            [cj * ck - si * sj * sk, -ci * sk, sj * ck + si * cj * sk],
            [cj * sk + si * sj * ck, ci * ck, sj * sk - si * cj * ck],
            [-ci * sj, si, ci * cj],
        ],
        dtype=np.float64,
    )


def gravity_n(lat_rad, h_m):
    """Navigation-frame gravity, down negative, matching ``ethupdate``."""
    s_l = np.sin(lat_rad)
    c_l = np.cos(lat_rad)
    sl2 = s_l * s_l
    m = RE * OMEGA_E ** 2 / G0
    beta = 2.5 * m - FLATTENING - (17.0 / 14.0) * m * FLATTENING
    beta1 = (5.0 * m * FLATTENING - FLATTENING ** 2) / 8.0
    g_l = G0 * (1.0 + beta * sl2 - beta1 * (2.0 * s_l * c_l) ** 2)
    h_r = h_m / (RE * (1.0 - FLATTENING * sl2))
    g = g_l * (1.0 - 2.0 * h_r - 5.0 * h_r ** 2)
    return np.array([0.0, 0.0, -g], dtype=np.float64)


def transport_rate_n(lat_rad, h_m, v_n):
    """Earth plus transport rate in ENU, rad/s."""
    s_l = np.sin(lat_rad)
    c_l = max(abs(np.cos(lat_rad)), 1e-7) * np.sign(np.cos(lat_rad) + 1e-15)
    sl2 = s_l * s_l
    sq = 1.0 - E2 * sl2
    rn = RE / np.sqrt(sq)
    rm = rn * (1.0 - E2) / sq
    rnh = rn + h_m
    rmh = rm + h_m
    v_e, v_n_, v_u = v_n
    w_nie = np.array([0.0, OMEGA_E * c_l, OMEGA_E * s_l])
    w_nen = np.array([-v_n_ / rmh, v_e / rnh, v_e / rnh * s_l / c_l])
    return w_nie + w_nen, g_from_rates(lat_rad, h_m, v_n, w_nie + w_nen)


def g_from_rates(lat_rad, h_m, v_n, w_nin):
    """Coriolis/gravity term ``gcc`` used by the PSINS velocity update."""
    w_nie = np.array([0.0, OMEGA_E * np.cos(lat_rad), OMEGA_E * np.sin(lat_rad)])
    w_nien = w_nie + w_nin
    gn = gravity_n(lat_rad, h_m)
    v = np.asarray(v_n, dtype=np.float64)
    gcc = np.array(
        [
            w_nien[2] * v[1] - w_nien[1] * v[2],
            w_nien[0] * v[2] - w_nien[2] * v[0],
            w_nien[1] * v[0] - w_nien[0] * v[1] + gn[2],
        ],
        dtype=np.float64,
    )
    return gcc


def specific_force_and_rate(lat_rad, h_m, v_n, a_n, cnb):
    """Body-frame specific force and angular rate that reproduce this motion."""
    w_nin, gcc = transport_rate_n(lat_rad, h_m, v_n)
    # insupdate: an = fn_n + gcc, and fn_n = -gn when stationary.
    fn = np.asarray(a_n, dtype=np.float64) - gcc
    cnb = np.asarray(cnb, dtype=np.float64)
    fb = cnb.T @ fn
    wib = cnb.T @ w_nin
    return fb, wib
