"""Calibrates the camera intrinsics used by the VIO, on the stream VIO reads
(lores 512x270 by default), with a printed chessboard.

Stop main.py first: the camera can only be opened by one program.
Run from the repo root on the Pi:
    python scripts/vioCalibrateIntrinsics.py --capture 25
        takes 25 views, one every 2 s: move and tilt the board between shots so it
        covers the whole image, near and far, especially the lower half (the ground).
or on saved images:
    python scripts/vioCalibrateIntrinsics.py --images "calib/*.png"

Writes image_size, camera_matrix and dist_coeffs to runtime/vio/calibration.yaml.
The focus must stay at threadCamera.GEOMETRY_CAMERA_CONTROLS["LensPosition"]:
recalibrate if it changes.
"""

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.algorithms.vio.vioConfig import CALIBRATION_PATH, save_calibration  # noqa: E402


def open_camera(size):
    """Starts picamera2 with the same lores stream and controls as threadCamera."""
    import picamera2

    from src.hardware.camera.threads.threadCamera import GEOMETRY_CAMERA_CONTROLS

    camera = picamera2.Picamera2()
    config = camera.create_preview_configuration(
        buffer_count=1, queue=False,
        main={"format": "RGB888", "size": (2048, 1080)},
        lores={"size": tuple(size)},
        encode="lores",
    )
    camera.configure(config)
    camera.start()
    supported = camera.camera_controls
    camera.set_controls({k: v for k, v in GEOMETRY_CAMERA_CONTROLS.items() if k in supported})
    time.sleep(1.0)
    return camera


def capture_gray(camera):
    frame = camera.capture_array("lores")
    return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420), cv2.COLOR_BGR2GRAY)


def find_corners(gray, pattern):
    found, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def board_points(pattern, square):
    cols, rows = pattern
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=int, metavar="N", help="capture N views with picamera2")
    source.add_argument("--images", help="glob of saved grey or colour images")
    parser.add_argument("--pattern", default="9x6", help="inner corners, columns x rows (default 9x6)")
    parser.add_argument("--square", type=float, default=0.025, help="square size in metres (default 0.025)")
    parser.add_argument("--size", default="512x270", help="stream size (default 512x270, the lores stream)")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between captures")
    parser.add_argument("--save-dir", help="also save the captured images here")
    parser.add_argument("--output", default=CALIBRATION_PATH)
    args = parser.parse_args()

    pattern = tuple(int(v) for v in args.pattern.lower().split("x"))
    size = tuple(int(v) for v in args.size.lower().split("x"))
    objectPoints, imagePoints = [], []

    def add_view(gray, label):
        if gray.shape[::-1] != size:
            print(f"{label}: size {gray.shape[1]}x{gray.shape[0]} is not {size[0]}x{size[1]}, skipped")
            return
        corners = find_corners(gray, pattern)
        if corners is None:
            print(f"{label}: board not found")
            return
        objectPoints.append(board_points(pattern, args.square))
        imagePoints.append(corners)
        print(f"{label}: ok ({len(imagePoints)} views)")

    if args.images:
        for path in sorted(glob.glob(args.images)):
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                add_view(gray, path)
    else:
        camera = open_camera(size)
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
        try:
            for i in range(args.capture):
                time.sleep(args.interval)
                gray = capture_gray(camera)
                if args.save_dir:
                    cv2.imwrite(os.path.join(args.save_dir, f"intrinsics_{i:03d}.png"), gray)
                add_view(gray, f"view {i + 1}/{args.capture}")
        finally:
            camera.stop()

    if len(imagePoints) < 10:
        print(f"only {len(imagePoints)} usable views, need at least 10")
        return 1

    rms, K, dist, _, _ = cv2.calibrateCamera(objectPoints, imagePoints, size, None, None)
    print(f"RMS reprojection error: {rms:.3f} px (aim for < 0.5)")
    print("camera_matrix:\n", K)
    print("dist_coeffs:", dist.ravel())
    save_calibration(
        {
            "image_size": list(size),
            "camera_matrix": K.tolist(),
            "dist_coeffs": dist.ravel().tolist(),
            "intrinsics_rms": float(rms),
        },
        args.output,
    )
    print(f"saved to {args.output}; now run scripts/vioCalibrateGround.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
