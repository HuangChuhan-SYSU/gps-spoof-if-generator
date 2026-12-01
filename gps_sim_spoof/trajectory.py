"""Trajectory and IMU on the receiver's time axis."""

import numpy as np
from scipy.signal import butter, filtfilt

from .constants import G0
from .geodesy import (
    cnb_from_att,
    ecef_to_enu,
    ecef_to_llh,
    enu_to_ecef,
    llh_to_ecef,
    specific_force_and_rate,
)

GRADES = {
    "consumer": {
        "gyro_bias_degph": 10.0,
        "accel_bias_ug": 2000.0,
        "gyro_arw_deg_sqrt_h": 0.3,
        "accel_vrw_ug_sqrt_hz": 200.0,
    },
    "tactical": {
        "gyro_bias_degph": 0.01,
        "accel_bias_ug": 100.0,
        "gyro_arw_deg_sqrt_h": 0.003,
        "accel_vrw_ug_sqrt_hz": 40.0,
    },
}


def _column(table, names):
    for name in names:
        if name in table:
            return table[name]
    return None


def read_csv_table(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        header = handle.readline().strip().lstrip("#")
    delimiter = "," if "," in header else None
    names = [item.strip() for item in (header.split(",") if delimiter else header.split())]
    data = np.genfromtxt(path, delimiter=delimiter, names=True, dtype=np.float64, encoding="utf-8-sig")
    if data.shape == ():
        data = np.array([data], dtype=data.dtype)
    return {name: np.asarray(data[name], dtype=np.float64) for name in names}


class Trajectory:
    def __init__(self, table):
        week = _column(table, ("gps_week", "week"))
        tow = _column(table, ("tow_s", "tow", "time_s"))
        lat = _column(table, ("lat_deg", "lat"))
        lon = _column(table, ("lon_deg", "lon"))
        height = _column(table, ("h_m", "h", "alt_m"))
        if any(item is None for item in (week, tow, lat, lon, height)):
            raise ValueError("轨迹至少需要 gps_week, tow_s, lat_deg, lon_deg, h_m")
        order = np.argsort(week * 604800.0 + tow)
        self.week = week[order]
        self.tow = tow[order]
        self.t_abs = self.week * 604800.0 + self.tow
        lat_rad = np.deg2rad(lat[order])
        lon_rad = np.deg2rad(lon[order])
        self.h = height[order]
        self.lat = lat_rad
        self.lon = lon_rad
        self.xyz = np.vstack([llh_to_ecef(self.lat[i], self.lon[i], self.h[i]) for i in range(self.tow.size)])
        self.attitude_valid = all(
            _column(table, (name,)) is not None for name in ("roll", "pitch", "yaw")
        )
        if self.attitude_valid:
            roll = np.deg2rad(_column(table, ("roll",))[order])
            pitch = np.deg2rad(_column(table, ("pitch",))[order])
            yaw = np.deg2rad(_column(table, ("yaw",))[order])
            # PSINS stores [pitch, roll, yaw].
            self.att = np.vstack([pitch, roll, yaw]).T
        else:
            self.att = np.full((self.tow.size, 3), np.nan)
        self.vn = self._velocity(table, order)
        self._static = self.tow.size == 1

    def _velocity(self, table, order):
        ve = _column(table, ("v_e", "ve"))
        vn = _column(table, ("v_n", "vn"))
        vu = _column(table, ("v_u", "vu"))
        if ve is not None and vn is not None and vu is not None:
            return np.vstack([ve[order], vn[order], vu[order]]).T
        if self.tow.size == 1:
            return np.zeros((1, 3))
        ecef_vel = np.gradient(self.xyz, self.t_abs, axis=0)
        dt = np.diff(self.t_abs)
        if np.any(dt <= 0.0):
            raise ValueError("轨迹时间必须严格递增")
        rate = 1.0 / np.median(dt)
        if self.tow.size >= 12 and rate > 2.0:
            corner = min(1.0, 0.4 * rate)
            b, a = butter(2, corner / (rate / 2.0))
            ecef_vel = filtfilt(b, a, ecef_vel, axis=0)
        out = np.vstack(
            [ecef_to_enu(ecef_vel[i], self.lat[i], self.lon[i]) for i in range(self.tow.size)]
        )
        return out

    def covers(self, week, tow0, tow1):
        start = week * 604800.0 + tow0
        end = week * 604800.0 + tow1
        if self._static:
            return True
        return self.t_abs[0] <= start + 1e-6 and self.t_abs[-1] >= end - 1e-6

    def at(self, week, tow):
        if self._static:
            index = 0
            lat, lon, h = self.lat[0], self.lon[0], self.h[0]
            xyz = self.xyz[0].copy()
            vn = self.vn[0].copy()
            att = self.att[0].copy()
        else:
            t_abs = week * 604800.0 + tow
            lat = np.interp(t_abs, self.t_abs, self.lat)
            lon = np.interp(t_abs, self.t_abs, self.lon)
            h = np.interp(t_abs, self.t_abs, self.h)
            xyz = np.array([np.interp(t_abs, self.t_abs, self.xyz[:, i]) for i in range(3)])
            vn = np.array([np.interp(t_abs, self.t_abs, self.vn[:, i]) for i in range(3)])
            if self.attitude_valid:
                att = np.array([np.interp(t_abs, self.t_abs, self.att[:, i]) for i in range(3)])
            else:
                att = np.full(3, np.nan)
        return {
            "lat": float(lat),
            "lon": float(lon),
            "h": float(h),
            "xyz": xyz,
            "vn": vn,
            "att": att,
            "attitude_valid": bool(self.attitude_valid and np.all(np.isfinite(att))),
        }


def antenna_state(body, lever_body_m):
    """Antenna phase center from the body origin. IMU stays at the origin."""
    lever = np.asarray(lever_body_m, dtype=np.float64)
    cnb = cnb_from_att(*body["att"]) if body["attitude_valid"] else np.eye(3)
    if np.linalg.norm(lever) != 0.0 and not body["attitude_valid"]:
        raise ValueError("杆臂非零时轨迹需要 roll, pitch, yaw")
    xyz = body["xyz"] + cnb @ lever
    vel_ecef = enu_to_ecef(body["vn"], body["lat"], body["lon"])
    return xyz, vel_ecef, cnb


def read_imu_csv(path):
    table = read_csv_table(path)
    time = _column(table, ("time_s", "tow_s", "t"))
    if time is None:
        raise ValueError("IMU 需要时间列 time_s 或 tow_s")
    groups = [
        ("dth_x", "dth_y", "dth_z", "dv_x", "dv_y", "dv_z"),
        ("wm_x", "wm_y", "wm_z", "vm_x", "vm_y", "vm_z"),
        ("gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"),
    ]
    found = None
    for names in groups:
        cols = [_column(table, (name,)) for name in names]
        if all(col is not None for col in cols):
            found = cols
            break
    if found is None and all(name in table for name in table) and len(table) >= 7:
        # PSINS order with a header of seven numeric names, time last or first.
        keys = list(table)
        if "time" in keys[-1] or keys[-1] in ("t", "tow_s", "time_s"):
            found = [table[keys[i]] for i in range(6)]
            time = table[keys[6]]
        elif keys[0] in ("t", "time_s", "tow_s"):
            found = [table[keys[i]] for i in range(1, 7)]
            time = table[keys[0]]
    if found is None:
        raise ValueError("IMU 需要角增量和速度增量各三列")
    order = np.argsort(time)
    imu = np.column_stack([col[order] for col in found] + [time[order]])
    return imu


def _grade_params(spec):
    grade = dict(GRADES[spec.get("grade", "tactical")])
    for key in list(grade):
        if spec.get(key) is not None:
            grade[key] = spec[key]
    return grade


def synthesize_imu(trajectory, week, tow0, tow1, spec):
    """Increments from the trajectory. Sensor errors are applied only here."""
    rate = float(spec.get("rate_hz", 100.0))
    ts = 1.0 / rate
    times = np.arange(tow0 + ts, tow1 + 0.5 * ts, ts)
    if times.size == 0:
        raise ValueError("仿真时长不足以生成 IMU")
    grade = _grade_params(spec)
    rng = np.random.default_rng(int(spec.get("seed", 1)))
    gyro_bias = np.deg2rad(grade["gyro_bias_degph"]) / 3600.0
    accel_bias = grade["accel_bias_ug"] * 1.0e-6 * G0
    gyro_sigma = np.deg2rad(grade["gyro_arw_deg_sqrt_h"]) / np.sqrt(3600.0) * np.sqrt(ts)
    accel_sigma = grade["accel_vrw_ug_sqrt_hz"] * 1.0e-6 * G0 * np.sqrt(ts)
    imu = np.zeros((times.size, 7))
    prev = None
    for i, tow in enumerate(times):
        body = trajectory.at(week, float(tow))
        prev_body = trajectory.at(week, float(tow - ts)) if prev is None else prev
        cnb = np.eye(3) if not body["attitude_valid"] else cnb_from_att(*body["att"])
        a_n = (body["vn"] - prev_body["vn"]) / ts
        fb, wib = specific_force_and_rate(body["lat"], body["h"], body["vn"], a_n, cnb)
        wm = wib * ts + gyro_bias * ts + rng.normal(0.0, gyro_sigma, 3)
        vm = fb * ts + accel_bias * ts + rng.normal(0.0, accel_sigma, 3)
        imu[i, 0:3] = wm
        imu[i, 3:6] = vm
        imu[i, 6] = tow
        prev = body
    return imu, True


def reference_avp(trajectory, week, imu):
    rows = []
    for tow in imu[:, 6]:
        body = trajectory.at(week, float(tow))
        att = body["att"] if body["attitude_valid"] else np.full(3, np.nan)
        rows.append([*att, *body["vn"], body["lat"], body["lon"], body["h"], float(tow)])
    return np.asarray(rows, dtype=np.float64)


def initial_avp(trajectory, week, tow0):
    body = trajectory.at(week, tow0)
    att = body["att"] if body["attitude_valid"] else np.zeros(3)
    return np.array([*att, *body["vn"], body["lat"], body["lon"], body["h"]], dtype=np.float64)
