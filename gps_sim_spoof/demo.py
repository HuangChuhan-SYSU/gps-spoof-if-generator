"""Write a static trajectory and a matching broadcast ephemeris for a short run."""

from pathlib import Path

import numpy as np

from .ephemeris import build_visible_constellation, write_rinex_nav


def write_demo_inputs(directory, week=2350, tow=144000.0, lat_deg=30.5, lon_deg=114.3, h_m=40.0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    traj = directory / "traj.csv"
    traj.write_text(
        "gps_week,tow_s,lat_deg,lon_deg,h_m\n"
        f"{week},{tow:.3f},{lat_deg:.8f},{lon_deg:.8f},{h_m:.3f}\n",
        encoding="utf-8",
    )
    ephemerides, alpha, beta = build_visible_constellation(lat_deg, lon_deg, h_m, week, tow, n_sat=6)
    nav = directory / "brdc.rnx"
    write_rinex_nav(nav, ephemerides, week, alpha, beta)
    return {"traj": str(traj), "nav": str(nav), "n_sat": len(ephemerides)}
