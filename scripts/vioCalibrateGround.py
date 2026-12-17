"""Calibrates where the camera sits relative to the ground (height, pitch, roll,
yaw, position), which gives VIO its metric scale. Run it after
scripts/vioCalibrateIntrinsics.py.

1. Put the car on flat ground (the track), wheels straight.
2. Lay the chessboard flat on the ground in front of the car, in view, with its
   edges parallel and perpendicular to the car's axis.
3. Measure the position of the board's centre (the centre of its inner-corner
   grid) in the vehicle frame: X forward from the rear axle, Y to the left of
   the car's centre line, in metres.

Stop main.py first, then run from the repo root on the Pi:
    python scripts/vioCalibrateGround.py --x 0.55 --y 0.0 --capture
or on a saved lores image:
    python scripts/vioCalibrateGround.py --x 0.55 --y 0.0 --image board.png

Writes camera_height, camera_pitch, camera_roll, camera_yaw, camera_x and
camera_y to runtime/vio/calibration.yaml. Repeat with the board at 2-3
different positions and check that the results agree to a few millimetres and
tenths of a degree.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.algorithms.vio.vioConfig import (  # noqa: E402
    CALIBRATION_PATH,
    camera_angles,
    load_calibration,
    save_calibration,
)

# the 8 ways an axis-aligned board can lie: 4 rotations, each optionally mirrored
BOARD_ORIENTATIONS = [
    np.array([[c, -s], [s, c]]) @ np.diag([1.0, m])
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))
    for m in (1.0, -1.0)
]


def solve_ground_pose(corners, pattern, square, centre, K, dist):
    """Camera pose relative to the ground from the image corners of a board
    whose centre is at centre=(x, y) in the vehicle frame. Returns
    (params dict, reprojection RMS px) or None."""
    cols, rows = pattern
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float64)
    offsets = (grid - [(cols - 1) / 2, (rows - 1) / 2]) * square
    best = None
    for orientation in BOARD_ORIENTATIONS:
        ground = offsets @ orientation.T + centre
        objectPoints = np.column_stack([ground, np.zeros(len(ground))])
        ok, rvec, tvec = cv2.solvePnP(objectPoints, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        position = -rotation.T @ tvec.ravel()
        pitch, roll, yaw = camera_angles(rotation)
        # keep physically possible poses: above the ground, looking forward and down
        if position[2] <= 0.02 or abs(yaw) > math.radians(45) or not 0 < pitch < math.radians(80):
            continue
        projected, _ = cv2.projectPoints(objectPoints, rvec, tvec, K, dist)
        rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))
        if best is None or rms < best[1]:
            params = {
                "camera_height": float(position[2]),
                "camera_pitch": float(pitch),
                "camera_roll": float(roll),
                "camera_yaw": float(yaw),
                "camera_x": float(position[0]),
                "camera_y": float(position[1]),
            }
            best = (params, rms)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", action="store_true", help="take the image with picamera2")
    source.add_argument("--image", help="saved image at the calibrated stream size")
    parser.add_argument("--x", type=float, required=True, help="board centre, metres forward of the rear axle")
    parser.add_argument("--y", type=float, required=True, help="board centre, metres left of the centre line")
    parser.add_argument("--pattern", default="9x6", help="inner corners, columns x rows (default 9x6)")
    parser.add_argument("--square", type=float, default=0.025, help="square size in metres (default 0.025)")
    parser.add_argument("--calibration", default=CALIBRATION_PATH)
    args = parser.parse_args()

    calib = load_calibration(args.calibration)
    if calib["nominal"] or "intrinsics_rms" not in calib:
        print("run scripts/vioCalibrateIntrinsics.py first")
        return 1
    size = tuple(int(v) for v in calib["image_size"])
    pattern = tuple(int(v) for v in args.pattern.lower().split("x"))

    from vioCalibrateIntrinsics import capture_gray, find_corners, open_camera

    if args.image:
        gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"cannot read {args.image}")
            return 1
    else:
        camera = open_camera(size)
        try:
            gray = capture_gray(camera)
        finally:
            camera.stop()
        cv2.imwrite("ground_calibration.png", gray)
    if gray.shape[::-1] != size:
        print(f"image is {gray.shape[1]}x{gray.shape[0]}, the intrinsics are for {size[0]}x{size[1]}")
        return 1

    corners = find_corners(gray, pattern)
    if corners is None:
        print("board not found: check it is fully in view and the --pattern")
        return 1
    K = np.asarray(calib["camera_matrix"], dtype=np.float64)
    dist = np.asarray(calib["dist_coeffs"], dtype=np.float64)
    result = solve_ground_pose(corners, pattern, args.square, np.array([args.x, args.y]), K, dist)
    if result is None:
        print("no plausible camera pose: check --x/--y, --square and the board orientation")
        return 1

    params, rms = result
    print(f"reprojection RMS: {rms:.3f} px")
    print(f"height {params['camera_height'] * 1000:.1f} mm, "
          f"pitch {math.degrees(params['camera_pitch']):.2f} deg, "
          f"roll {math.degrees(params['camera_roll']):.2f} deg, "
          f"yaw {math.degrees(params['camera_yaw']):.2f} deg, "
          f"position x {params['camera_x'] * 1000:.1f} mm y {params['camera_y'] * 1000:.1f} mm")
    save_calibration(params, args.calibration)
    print(f"saved to {args.calibration}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(main())
