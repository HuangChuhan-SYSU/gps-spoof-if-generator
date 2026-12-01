"""Authentic and spoof code/carrier states inside one sampling block."""

import numpy as np

from .ca import generate_ca_code, sample_ca
from .constants import C, F_CA, F_L1
from .ephemeris import geometric_range, propagation_delays_m
from .geodesy import cnb_from_att, ecef_to_enu, ecef_to_llh, enu_to_ecef
from .navbits import build_nav_bits, nav_signs
from .power import advantage_db, amplitude_ratio, elevation_amplitude
from .trajectory import antenna_state


def wrap_chips(delta):
    return (np.asarray(delta) + 511.5) % 1023.0 - 511.5


def _wrap_rad(angle):
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def code_phase_chips(t_rx, rho_m):
    t_tx = np.asarray(t_rx, dtype=np.float64) - np.asarray(rho_m, dtype=np.float64) / C
    frac = t_tx - np.floor(t_tx)
    return np.mod(frac * F_CA, 1023.0)


def carrier_phase_rad(rho_m, extra_rad=0.0):
    cycles = F_L1 * np.asarray(rho_m, dtype=np.float64) / C
    return extra_rad - 2.0 * np.pi * (cycles - np.floor(cycles))


class SignalModel:
    def __init__(self, scene, trajectory, ephemerides, iono_alpha, iono_beta):
        self.scene = scene
        self.trajectory = trajectory
        self.ephemerides = ephemerides
        self.alpha = np.asarray(iono_alpha, dtype=np.float64)
        self.beta = np.asarray(iono_beta, dtype=np.float64)
        self.week = int(scene["gps_week"])
        self.tow0 = float(scene["tow0_s"])
        self.edges = scene["edges_s"]
        self.profile = scene["pull_profile"]
        self.power = scene["power"]
        self.lever = np.array(scene["lever_arm_body_m"], dtype=np.float64)
        self.codes = {prn: generate_ca_code(prn) for prn in ephemerides}
        t_end = self.tow0 + self.edges["t_end"]
        self.nav = {
            prn: build_nav_bits(eph, self.tow0 - 0.2, t_end + 0.2)
            for prn, eph in ephemerides.items()
        }
        self.spoofed = self._select_prns()
        self.cn0_hz = 10.0 ** ((float(scene["cn0_target_dbhz"]) - float(scene["cn0_degrade_db"])) / 10.0)

    def file_time(self, tow):
        return float(tow) - self.tow0

    def _select_prns(self):
        body = self.trajectory.at(self.week, self.tow0)
        ant, _, _ = antenna_state(body, self.lever)
        visible = []
        for prn, eph in self.ephemerides.items():
            geo = geometric_range(ant, np.zeros(3), self.tow0, eph)
            _, _, _, el = propagation_delays_m(self.tow0, ant, geo["sat_xyz"], self.alpha, self.beta)
            if el >= np.deg2rad(self.scene["elevation_mask_deg"]):
                visible.append(int(prn))
        mode = self.scene["prns"].get("mode", "all_above_mask")
        include = {int(p) for p in self.scene["prns"].get("include") or []}
        exclude = {int(p) for p in self.scene["prns"].get("exclude") or []}
        if mode == "list":
            chosen = [prn for prn in visible if prn in include and prn not in exclude]
        else:
            chosen = [prn for prn in visible if prn not in exclude]
        if not chosen:
            raise ValueError("没有高于截止角的可欺骗卫星")
        return set(chosen)

    def _offset(self, tow, body):
        """Return ENU offset, ENU rate, and whether this is a common delay."""
        mode = str(self.scene["pull"].get("mode", "position"))
        t_rel = self.file_time(tow) - self.edges["t_T3"]
        distance = self.profile.offset_m(t_rel)
        speed = self.profile.velocity_mps(t_rel) if 0.0 < t_rel < self.profile.duration_s else 0.0
        if t_rel >= self.profile.duration_s:
            speed = 0.0
        if mode == "common_delay":
            return np.zeros(3), np.zeros(3), float(distance), float(speed)
        az = float(self.scene["pull"]["azimuth_deg"])
        el = float(self.scene["pull"]["elevation_deg"])
        azr, elr = np.deg2rad(az), np.deg2rad(el)
        direction = np.array(
            [np.sin(azr) * np.cos(elr), np.cos(azr) * np.cos(elr), np.sin(elr)],
            dtype=np.float64,
        )
        frame = str(self.scene["pull"].get("frame", "enu")).lower()
        if frame == "body":
            if not body["attitude_valid"]:
                raise ValueError("机体系牵引需要姿态")
            direction = cnb_from_att(*body["att"]) @ direction
        return direction * distance, direction * speed, 0.0, 0.0

    def state_at(self, tow):
        body = self.trajectory.at(self.week, float(tow))
        ant_xyz, ant_vel, _ = antenna_state(body, self.lever)
        d_enu, v_enu, common_m, common_rate = self._offset(tow, body)
        lat, lon, _ = ecef_to_llh(ant_xyz)
        d_ecef = enu_to_ecef(d_enu, lat, lon)
        v_ecef = enu_to_ecef(v_enu, lat, lon)
        fake_xyz = ant_xyz + d_ecef
        fake_vel = ant_vel + v_ecef
        clock = float(self.scene["clock"].get("bias_s", 0.0)) + float(
            self.scene["clock"].get("drift_sps", 0.0)
        ) * self.file_time(tow)
        clock_rate = float(self.scene["clock"].get("drift_sps", 0.0))
        rows = []
        for prn, eph in self.ephemerides.items():
            auth = geometric_range(ant_xyz, ant_vel, tow, eph)
            iono, tropo, az, el = propagation_delays_m(tow, ant_xyz, auth["sat_xyz"], self.alpha, self.beta)
            if el < 0.0:
                continue
            spoof_geo = geometric_range(fake_xyz, fake_vel, tow, eph)
            rho_a = auth["range_m"] + iono + tropo - C * auth["sat_clk_s"]
            rhodot_a = auth["range_rate_mps"] - C * auth["sat_clk_rate"]
            rho_s = (
                spoof_geo["range_m"]
                + iono
                + tropo
                - C * spoof_geo["sat_clk_s"]
                + C * clock
                + common_m
            )
            rhodot_s = spoof_geo["range_rate_mps"] - C * spoof_geo["sat_clk_rate"] + C * clock_rate + common_rate
            coherent = bool(self.scene["carrier"].get("coherent", True))
            rho_carrier = rho_s if coherent else rho_a
            rhodot_carrier = rhodot_s if coherent else rhodot_a
            mismatch_hz = float(self.scene["carrier"].get("doppler_mismatch_hz", 0.0))
            code_bias = float(self.scene["carrier"].get("code_mismatch_chip", 0.0))
            phase0 = np.deg2rad(float(self.scene["carrier"].get("initial_phase_deg", 0.0)))
            file_t = self.file_time(tow)
            adv = advantage_db(file_t, (self.edges["t_T2"], self.edges["t_T3"], self.edges["t_T4"]), self.power, prn)
            amp_a = elevation_amplitude(el)
            transmitting = file_t >= self.edges["t_T2"] and int(prn) in self.spoofed
            amp_s = amp_a * amplitude_ratio(adv) if transmitting else 0.0
            chip_a = float(np.mod(code_phase_chips(tow, rho_a), 1023.0))
            chip_s = float(np.mod(code_phase_chips(tow, rho_s) + code_bias, 1023.0))
            f_bb_a = -F_L1 * rhodot_a / C
            f_bb_s = -F_L1 * rhodot_carrier / C + mismatch_hz
            f_code_a = F_CA * (1.0 - rhodot_a / C)
            f_code_s = F_CA * (1.0 - rhodot_s / C)
            los = auth["los_ecef"]
            delta_p = fake_xyz - ant_xyz
            delta_v = fake_vel - ant_vel
            los_range = float(np.dot(los, delta_p))
            los_rate = float(np.dot(los, delta_v))
            geom_rate = (spoof_geo["range_rate_mps"] - auth["range_rate_mps"]) - los_rate
            rows.append(
                {
                    "prn": int(prn),
                    "spoofed": bool(int(prn) in self.spoofed),
                    "elevation_deg": float(np.rad2deg(el)),
                    "azimuth_deg": float(np.rad2deg(az)),
                    "rho_auth_m": float(rho_a),
                    "rho_spoof_m": float(rho_s),
                    "rhodot_auth_mps": float(rhodot_a),
                    "rhodot_spoof_mps": float(rhodot_s),
                    "code_auth_chip": chip_a,
                    "code_spoof_chip": chip_s,
                    "code_diff_chip": float(wrap_chips(chip_s - chip_a)),
                    "code_diff_m": float(wrap_chips(chip_s - chip_a) * C / F_CA),
                    "doppler_auth_hz": float(f_bb_a),
                    "doppler_spoof_hz": float(f_bb_s),
                    "doppler_diff_hz": float(f_bb_s - f_bb_a),
                    "carrier_diff_rad": float(
                        _wrap_rad(
                            phase0
                            + 2.0 * np.pi * mismatch_hz * file_t
                            - 2.0 * np.pi * F_L1 * (rho_carrier - rho_a) / C
                        )
                    ),
                    "advantage_db": float(adv if transmitting else 0.0),
                    "command_advantage_db": float(adv),
                    "amp_auth": float(amp_a),
                    "amp_spoof": float(amp_s),
                    "los_ecef": los,
                    "los_dot_dp_m": los_range,
                    "los_dot_dv_mps": los_rate,
                    "geometric_rate_mps": float(geom_rate),
                    "clock_range_m": float(C * clock + common_m),
                    "los_range_error_m": float(los_range - ((rho_s - rho_a) - (C * clock + common_m))),
                    "f_code_auth_hz": float(f_code_a),
                    "f_code_spoof_hz": float(f_code_s),
                    "rho_carrier_m": float(rho_carrier),
                    "rhodot_carrier_mps": float(rhodot_carrier),
                    "code_bias_chip": code_bias,
                    "mismatch_hz": mismatch_hz,
                    "phase0_rad": float(phase0),
                    "eph": eph,
                }
            )
        fake_llh = ecef_to_llh(fake_xyz)
        true_llh = np.array([body["lat"], body["lon"], body["h"]])
        return {
            "tow_s": float(tow),
            "file_s": self.file_time(tow),
            "true_llh": true_llh,
            "fake_llh": fake_llh,
            "true_ecef": ant_xyz,
            "fake_ecef": fake_xyz,
            "offset_enu_m": d_enu,
            "offset_vel_enu_mps": v_enu,
            "body_vn": body["vn"],
            "satellites": rows,
        }

    def render(self, tow, n, fs, prns=None):
        """Sample one block. Authentic and spoof stay in separate accumulators."""
        n = int(n)
        k = np.arange(n, dtype=np.float64)
        t = float(tow) + k / fs
        snapshot = self.state_at(tow)
        auth = np.zeros(n, dtype=np.complex128)
        spoof = np.zeros(n, dtype=np.complex128)
        dt = k / fs
        for row in snapshot["satellites"]:
            if prns is not None and row["prn"] not in prns:
                continue
            rho_a = row["rho_auth_m"] + row["rhodot_auth_mps"] * dt
            chips_a = code_phase_chips(t, rho_a)
            code_a = sample_ca(self.codes[row["prn"]], chips_a)
            signs = nav_signs(self.nav[row["prn"]], t - rho_a / C)
            carr_a = np.exp(1j * carrier_phase_rad(rho_a))
            auth += row["amp_auth"] * signs * code_a * carr_a
            if row["amp_spoof"] != 0.0:
                rho_s = row["rho_spoof_m"] + row["rhodot_spoof_mps"] * dt
                rho_c = row["rho_carrier_m"] + row["rhodot_carrier_mps"] * dt
                chips_s = code_phase_chips(t, rho_s) + row["code_bias_chip"]
                code_s = sample_ca(self.codes[row["prn"]], chips_s)
                extra = row["phase0_rad"] + 2.0 * np.pi * row["mismatch_hz"] * (t - self.tow0)
                carr_s = np.exp(1j * carrier_phase_rad(rho_c, extra))
                spoof += row["amp_spoof"] * signs * code_s * carr_s
        return auth, spoof, snapshot

    def noise_sigma(self, fs):
        # Complex envelope power of a zenith satellite is 1. C/N0 = A^2 * fs / (2 sigma^2).
        return float(np.sqrt(fs / (2.0 * self.cn0_hz)))

    def peak_bound(self, fs):
        max_db = max(
            self.power["t2_start_db"],
            self.power["t2_end_db"],
            self.power["t3_end_db"],
        )
        ratio = amplitude_ratio(max_db)
        snapshot = self.state_at(self.tow0)
        sum_auth = 0.0
        sum_spoof = 0.0
        for row in snapshot["satellites"]:
            sum_auth += row["amp_auth"]
            if row["spoofed"]:
                sum_spoof += row["amp_auth"] * max(ratio, 1.0)
        sigma = self.noise_sigma(fs)
        return sum_auth + sum_spoof + 12.0 * sigma
