"""Pull-off distance profiles. Two of distance, duration and peak speed fix the third."""

import numpy as np


class PullProfile:
    def __init__(self, kind, distance_m, duration_s, speed_mps, abrupt, meta):
        self.kind = kind
        self.distance_m = float(distance_m)
        self.duration_s = float(duration_s)
        self.speed_mps = float(speed_mps)
        self.abrupt = bool(abrupt)
        self.meta = dict(meta)

    def offset_m(self, t_rel):
        t_rel = np.asarray(t_rel, dtype=np.float64)
        scalar = t_rel.ndim == 0
        values = [self._offset_scalar(float(t)) for t in np.atleast_1d(t_rel)]
        out = np.array(values, dtype=np.float64)
        return float(out[0]) if scalar else out

    def velocity_mps(self, t_rel):
        t_rel = float(t_rel)
        if t_rel <= 0.0 or t_rel >= self.duration_s:
            return 0.0
        dt = 1.0e-4
        return (self._offset_scalar(t_rel + dt) - self._offset_scalar(max(t_rel - dt, 0.0))) / (
            dt + min(dt, t_rel)
        )

    def _offset_scalar(self, t_rel):
        if t_rel <= 0.0:
            return 0.0
        if t_rel >= self.duration_s:
            return self.distance_m
        return float(self.meta["shape"](t_rel))


def _need_two(distance, duration, speed):
    given = [value for value in (distance, duration, speed) if value is not None]
    if len(given) < 2:
        raise ValueError("牵引剖面需要在距离、时长、最大速度中至少给出两个")


def _solve_constant_velocity(distance, duration, speed, abrupt, blend_s):
    if abrupt:
        if distance is None:
            distance = speed * duration
        elif duration is None:
            duration = distance / speed
        else:
            speed = distance / duration
        if speed <= 0.0 or duration <= 0.0 or distance <= 0.0:
            raise ValueError("恒定速度剖面的距离、时长和速度必须为正")

        def shape(t, speed=speed):
            return speed * t

        return distance, duration, speed, {
            "shape": shape,
            "blend_s": 0.0,
            "cruise_mps": speed,
        }

    blend = float(2.0 if blend_s is None else blend_s)
    if blend <= 0.0:
        raise ValueError("非阶跃恒定速度的过渡时间必须为正")
    if distance is None:
        if duration <= 2.0 * blend:
            raise ValueError("时长不足以容纳两端的速度过渡")
        distance = speed * (duration - blend)
    elif duration is None:
        duration = distance / speed + blend
    else:
        if duration <= blend:
            raise ValueError("时长不足以容纳两端的速度过渡")
        speed = distance / (duration - blend)
    if min(distance, duration, speed) <= 0.0:
        raise ValueError("恒定速度剖面的距离、时长和速度必须为正")
    ramp_distance = speed * blend
    if ramp_distance >= distance:
        duration = 1.875 * distance / speed
        return _solve_s_curve(distance, duration, None)

    cruise = speed
    t_cruise = (distance - ramp_distance) / cruise
    duration = t_cruise + 2.0 * blend

    def shape(t, blend=blend, cruise=cruise, t_cruise=t_cruise):
        if t < blend:
            return 0.5 * cruise * (t - blend / np.pi * np.sin(np.pi * t / blend))
        if t < blend + t_cruise:
            return 0.5 * cruise * blend + cruise * (t - blend)
        tr = t - blend - t_cruise
        s_up = 0.5 * cruise * blend + cruise * t_cruise
        return s_up + 0.5 * cruise * (tr + blend / np.pi * np.sin(np.pi * tr / blend))

    return distance, duration, cruise, {
        "shape": shape,
        "blend_s": blend,
        "cruise_mps": cruise,
    }


def _solve_constant_accel(distance, duration, speed):
    # Symmetric triangle: D = v_max * T / 2, and the relative speed is zero at both ends.
    if distance is None:
        distance = speed * duration / 2.0
    elif duration is None:
        duration = 2.0 * distance / speed
    else:
        speed = 2.0 * distance / duration
    if min(distance, duration, speed) <= 0.0:
        raise ValueError("恒定加速度剖面的距离、时长和最大速度必须为正")
    half = duration / 2.0
    accel = speed / half

    def shape(t, half=half, accel=accel, speed=speed):
        if t <= half:
            return 0.5 * accel * t * t
        td = t - half
        return 0.5 * accel * half * half + speed * td - 0.5 * accel * td * td

    return distance, duration, speed, {"shape": shape, "accel_mps2": accel}


def _solve_s_curve(distance, duration, speed):
    # Minimum-jerk polynomial. Peak speed is 1.875 * D / T.
    factor = 1.875
    if distance is None:
        distance = speed * duration / factor
    elif duration is None:
        duration = factor * distance / speed
    else:
        speed = factor * distance / duration
    if min(distance, duration, speed) <= 0.0:
        raise ValueError("S 曲线的距离、时长和最大速度必须为正")

    def shape(t, distance=distance, duration=duration):
        tau = t / duration
        return distance * (10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5)

    return distance, duration, speed, {
        "shape": shape,
        "jerk_peak_mps3": 60.0 * distance / duration ** 3,
    }


def _solve_piecewise(segments, distance_target):
    if not segments:
        raise ValueError("分段剖面至少需要一段")
    pieces = []
    distance_raw = 0.0
    cursor = 0.0
    for seg in segments:
        dur = float(seg["duration_s"])
        v0 = float(seg["v0_mps"])
        v1 = float(seg.get("v1_mps", v0))
        if dur <= 0.0:
            raise ValueError("分段时长必须为正")
        pieces.append((cursor, dur, v0, v1, distance_raw))
        distance_raw += 0.5 * (v0 + v1) * dur
        cursor += dur
    if distance_raw == 0.0:
        raise ValueError("分段剖面的积分距离不能为 0")
    scale = 1.0 if distance_target is None else float(distance_target) / distance_raw
    distance = distance_raw * scale
    peak = max(max(abs(p[2]), abs(p[3])) for p in pieces) * abs(scale)

    def shape(t, pieces=pieces, scale=scale, distance=distance):
        for t0, dur, v0, v1, s0 in pieces:
            if t <= t0 + dur:
                x = min(max(t - t0, 0.0), dur)
                return scale * (s0 + v0 * x + 0.5 * (v1 - v0) * x * x / dur)
        return distance

    return distance, cursor, peak, {
        "shape": shape,
        "scale": scale,
        "unscaled_distance_m": distance_raw,
    }


def resolve_pull(spec):
    """Build a pull profile from a scene fragment.

    Abrupt constant velocity may step the relative speed. The S curve, the
    constant-acceleration triangle and the non-abrupt velocity profile all
    start and stop at zero relative speed.
    """
    spec = dict(spec or {})
    kind = str(spec.get("profile", "s_curve")).lower()
    abrupt = bool(spec.get("abrupt", False))
    if spec.get("segments"):
        distance, duration, speed, meta = _solve_piecewise(spec["segments"], spec.get("distance_m"))
        kind = "piecewise"
    else:
        distance = spec.get("distance_m")
        duration = spec.get("duration_s")
        speed = spec.get("speed_mps")
        _need_two(distance, duration, speed)
        if kind in ("constant_velocity", "const_velocity", "velocity"):
            kind = "constant_velocity"
            distance, duration, speed, meta = _solve_constant_velocity(
                distance, duration, speed, abrupt, spec.get("blend_s")
            )
        elif kind in ("constant_acceleration", "const_accel", "acceleration"):
            kind = "constant_acceleration"
            abrupt = False
            distance, duration, speed, meta = _solve_constant_accel(distance, duration, speed)
        elif kind in ("s_curve", "scurve", "jerk"):
            kind = "s_curve"
            abrupt = False
            distance, duration, speed, meta = _solve_s_curve(distance, duration, speed)
        else:
            raise ValueError(f"未知的速率剖面: {kind}")
    meta["commanded_distance_m"] = spec.get("distance_m")
    meta["commanded_duration_s"] = spec.get("duration_s")
    meta["commanded_speed_mps"] = spec.get("speed_mps")
    return PullProfile(kind, distance, duration, speed, abrupt, meta)
