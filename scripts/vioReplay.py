"""Replays a VIO log (recorded by threadVIO with RECORD on) through the same
estimator the car runs, for tuning on a PC.

Run from the repo root:
    python scripts/vioReplay.py runtime/vio_logs/<log>                   # trajectory + summary
    python scripts/vioReplay.py runtime/vio_logs/<log> --plot            # needs matplotlib
    python scripts/vioReplay.py runtime/vio_logs/<log> --out traj.csv
    python scripts/vioReplay.py runtime/vio_logs/<log> --calib-dt [--write]
        estimates the IMU -> camera time offset and checks the IMU yaw sign by
        cross-correlating the VO yaw rate with the IMU yaw rate. --write stores
        imu_time_offset in runtime/vio/calibration.yaml.

The log's own calibration.yaml is used unless --calibration is given.
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.algorithms.vio.vioConfig import CALIBRATION_PATH, load_calibration, save_calibration  # noqa: E402
from src.algorithms.vio.vioEstimator import VioEstimator  # noqa: E402
from src.algorithms.vio.vioRecorder import read_log  # noqa: E402


def replay(logDir, calib, config=None):
    """Runs the log through a VioEstimator. Returns (trajectory, voRates, imuYaws):
    trajectory rows (t, x, y, yaw, v, omega, status), VO yaw rates (t, rate)
    and raw IMU headings (t, yaw in rad, before sign/offset)."""
    estimator = VioEstimator(calib, config)
    trajectory, voRates, imuYaws = [], [], []
    for event in read_log(logDir):
        kind = event["type"]
        if kind == "imu":
            estimator.add_imu(event)
            imuYaws.append((float(event["t"]), float(event["yaw"]) * calib["imu_angle_scale"]))
        elif kind == "speed":
            estimator.set_speed(event["value"])
        elif kind == "steer":
            estimator.set_steer(event["value"])
        elif kind == "flush":
            estimator.flush_stale_imu(float(event["t"]))
        elif kind == "reset":
            value = event["value"]
            if isinstance(value, dict) and all(k in value for k in ("x", "y", "yaw")):
                estimator.set_pose(float(value["x"]), float(value["y"]), float(value["yaw"]))
            else:
                estimator.reset()
        elif kind == "frame":
            frame = cv2.imread(os.path.join(logDir, event["file"]), cv2.IMREAD_GRAYSCALE)
            if frame is None:
                print(f"missing frame {event['file']}", file=sys.stderr)
                continue
            status = estimator.add_frame(frame, float(event["t"]))
            state = estimator.ekf.state
            trajectory.append((float(event["t"]), *(float(v) for v in state[:5]), status))
            if estimator.lastVo is not None:
                voRates.append((float(event["t"]), estimator.lastVo.dyaw / estimator.lastVo.dt))
    return trajectory, voRates, imuYaws


def estimate_imu_time_offset(voRates, imuYaws, maxLag=0.5, step=0.01):
    """Returns (offset, correlation): the time to add to ImuSample["t"] so the
    IMU yaw rate lines up with the VO yaw rate. A negative correlation means
    imu_yaw_sign is wrong."""
    if len(voRates) < 10 or len(imuYaws) < 10:
        raise ValueError("not enough VO and IMU data: drive with some turns")
    imuT = np.array([t for t, _ in imuYaws])
    imuYaw = np.unwrap(np.array([y for _, y in imuYaws]))
    imuRateT = (imuT[1:] + imuT[:-1]) / 2
    imuRate = np.diff(imuYaw) / np.maximum(np.diff(imuT), 1e-3)
    voT = np.array([t for t, _ in voRates])
    voRate = np.array([r for _, r in voRates])

    grid = np.arange(max(voT[0], imuRateT[0]) + maxLag, min(voT[-1], imuRateT[-1]) - maxLag, step)
    if len(grid) < 20:
        raise ValueError("the log is too short for the time-offset estimate")
    vo = np.interp(grid, voT, voRate)
    vo = vo - vo.mean()
    best = (0.0, 0.0)
    for lag in np.arange(-maxLag, maxLag + step / 2, step):
        imu = np.interp(grid + lag, imuRateT, imuRate)
        imu = imu - imu.mean()
        denominator = np.linalg.norm(vo) * np.linalg.norm(imu)
        if denominator == 0:
            continue
        correlation = float(vo @ imu / denominator)
        if abs(correlation) > abs(best[1]):
            best = (float(lag), correlation)
    lag, correlation = best
    # the IMU sample stamped t describes the instant t - lag
    return -lag, correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", help="log folder (runtime/vio_logs/<date-time>)")
    parser.add_argument("--calibration", help="calibration file (default: the log's calibration.yaml)")
    parser.add_argument("--out", help="write the trajectory to this CSV file")
    parser.add_argument("--plot", action="store_true", help="plot the trajectory (needs matplotlib)")
    parser.add_argument("--calib-dt", action="store_true", help="estimate the IMU -> camera time offset")
    parser.add_argument("--write", action="store_true", help="with --calib-dt: save imu_time_offset")
    args = parser.parse_args()

    calibrationPath = args.calibration or os.path.join(args.log, "calibration.yaml")
    calib = load_calibration(calibrationPath)
    if calib["nominal"]:
        print(f"warning: {calibrationPath} not found, using the nominal calibration")

    trajectory, voRates, imuYaws = replay(args.log, calib)
    if not trajectory:
        print("no frames in the log")
        return 1

    statuses = [row[6] for row in trajectory]
    distance = sum(
        math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(trajectory, trajectory[1:])
    )
    start, end = trajectory[0], trajectory[-1]
    closure = math.hypot(end[1] - start[1], end[2] - start[2])
    print(f"frames: {len(trajectory)}  duration: {end[0] - start[0]:.1f} s  IMU samples: {len(imuYaws)}")
    for status in ("features", "ecc", "predict"):
        print(f"  {status:9s} {statuses.count(status) / len(statuses):6.1%}")
    print(f"end pose: x={end[1]:.3f} m  y={end[2]:.3f} m  yaw={math.degrees(end[3]):.1f} deg")
    print(f"distance travelled: {distance:.2f} m")
    if distance > 0:
        print(f"start-to-end distance: {closure:.3f} m ({closure / distance:.1%} of the distance; "
              "this is the loop-closure error if the drive ended at its start)")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "x", "y", "yaw", "v", "omega", "status"])
            writer.writerows(trajectory)
        print(f"trajectory written to {args.out}")

    if args.calib_dt:
        # imuYaws keep the raw ImuSample times, so this is the full offset, not a correction
        offset, correlation = estimate_imu_time_offset(voRates, imuYaws)
        print(f"IMU time offset: {offset:+.3f} s (correlation {correlation:+.2f})")
        if correlation < 0:
            print("the correlation is negative: flip imu_yaw_sign in the calibration")
        if abs(correlation) < 0.5:
            print("weak correlation: record a drive with clear left and right turns")
        elif args.write:
            save_calibration({"imu_time_offset": round(offset, 3)}, CALIBRATION_PATH)
            print(f"imu_time_offset saved to {CALIBRATION_PATH}")

    if args.plot:
        import matplotlib.pyplot as plt

        xs = [row[1] for row in trajectory]
        ys = [row[2] for row in trajectory]
        plt.plot(xs, ys, "-")
        plt.plot(xs[0], ys[0], "go", label="start")
        plt.plot(xs[-1], ys[-1], "rx", label="end")
        plt.axis("equal")
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        plt.legend()
        plt.title(os.path.basename(os.path.normpath(args.log)))
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
