"""Command line for the offline authentic-plus-spoof generator."""

import argparse

from .scene import load_scene_file
from .simulate import run_scenario


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="gps-sim-spoof",
        description="生成真实信号与同步欺骗叠加的 GPS L1 C/A 基带文件和真值。不发射射频。",
    )
    parser.add_argument("--traj", required=True, help="真实轨迹 CSV")
    parser.add_argument("--imu", default=None, help="IMU 增量 CSV；省略时按场景等级生成")
    parser.add_argument("--nav", required=True, help="RINEX 导航文件")
    parser.add_argument("--scenario", required=True, help="单场景或场景表 JSON")
    parser.add_argument("--out", required=True, help="输出根目录，其下为各场景子目录")
    parser.add_argument("--no-selfcheck", action="store_true")
    args = parser.parse_args(argv)
    failed = []
    for scene in load_scene_file(args.scenario):
        print(f"生成 {scene['name']}", flush=True)
        report = run_scenario(
            args.traj,
            args.imu,
            args.nav,
            scene,
            args.out,
            selfcheck=not args.no_selfcheck,
        )
        print(f"  {scene['name']}: {'通过' if report['passed'] else '失败'} -> {report['out_dir']}", flush=True)
        if not report["passed"]:
            failed.append(scene["name"])
    if failed:
        print("失败场景: " + ", ".join(failed), flush=True)
        return 1
    return 0
