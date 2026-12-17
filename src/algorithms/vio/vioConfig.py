"""Configuration and calibration for the planar visual-inertial odometry (VIO).

Frames used everywhere in src/algorithms/vio:
    vehicle frame: origin on the ground under the rear axle, x forward, y left,
                   z up; yaw is counter-clockwise positive (radians).
    camera frame:  OpenCV convention, x right, y down, z along the optical axis.

The calibration is per car and lives in runtime/vio/calibration.yaml (relative
to the repo root), written by scripts/vioCalibrateIntrinsics.py and
scripts/vioCalibrateGround.py. Without it a nominal calibration is used so the
pipeline runs (e.g. with --dev), but its metric output is not trustworthy.
"""

import copy
import math
import os

import numpy as np

CALIBRATION_PATH = os.path.join("runtime", "vio", "calibration.yaml")

# Tunables of the algorithm (not per-car measurements).
DEFAULT_CONFIG = {
    # --- feature tracking (groundVO) ---
    "MAX_FEATURES": 200,          # Shi-Tomasi corners kept per frame
    "MIN_FEATURES": 80,           # re-detect when fewer are tracked
    "FEATURE_QUALITY": 0.01,
    "FEATURE_MIN_DISTANCE": 8,    # px
    "KLT_WINDOW": 21,             # px
    "KLT_LEVELS": 3,
    "FB_MAX_ERROR": 1.0,          # px, forward-backward tracking consistency
    # --- ground region of interest (vehicle frame, metres) ---
    "ROI_X_MIN": 0.15,
    "ROI_X_MAX": 1.5,             # far points are too imprecise once on the ground
    "ROI_Y_MAX": 0.8,             # |y|
    "ROI_EXCLUDE_BOTTOM_ROWS": 0,  # image rows hidden by the car body
    # --- rigid motion estimate ---
    "RANSAC_ITERATIONS": 100,
    "RANSAC_THRESHOLD": 0.01,     # m
    "MIN_INLIERS": 12,
    "MIN_INLIER_RATIO": 0.4,
    "MAX_SPEED": 2.0,             # m/s, larger VO motions are rejected as outliers
    "MAX_YAW_RATE": 3.0,          # rad/s
    # --- direct (ECC) fallback on the bird's-eye image ---
    "ECC_ENABLED": True,
    "BEV_RESOLUTION": 0.01,       # m per bird's-eye pixel
    "ECC_ITERATIONS": 30,
    "ECC_EPSILON": 1e-4,
    "ECC_MIN_CORRELATION": 0.6,
    "ECC_MIN_STD": 4.0,           # grey levels: below this the ground has no texture
    "ECC_SIGMA_XY": 0.01,         # m, per-frame noise of an ECC estimate
    "ECC_SIGMA_YAW": 0.01,        # rad
    # --- vehicle model and inputs ---
    "PITCH_COMPENSATION": False,  # enable once IMU_PITCH_SIGN is verified on the car
    "SPEED_TIME_CONSTANT": 0.3,   # s, how fast the real speed follows the command
    # --- EKF noise (standard deviations) ---
    "Q_POSITION": 0.02,           # m / sqrt(s)
    "Q_YAW": 0.01,                # rad / sqrt(s)
    "Q_SPEED": 0.5,               # m/s / sqrt(s), commands are not measurements
    "Q_YAW_RATE": 1.0,            # rad/s / sqrt(s)
    "Q_IMU_BIAS": 0.0005,         # rad / sqrt(s), IMU heading drift. Larger lets a VO yaw bias
                                  # leak into the heading; smaller trusts the IMU heading more
    "R_VO_SPEED_MIN": 0.01,       # m/s
    "R_VO_YAW_RATE_MIN": 0.02,    # rad/s
    "R_IMU_YAW": math.radians(1.0),
    "R_ZUPT": 0.005,
    "R_LOCSYS": 0.15,             # m
    "IMU_GATE": 6.63,             # chi-square 1 dof, 99 %
    "IMU_GATE_MAX_REJECTS": 10,   # then the IMU heading offset is re-initialised
    "LOCSYS_GATE": 9.21,          # chi-square 2 dof, 99 %
    "LOCSYS_ENABLED": False,      # only after VioReset put the odometry frame on the map
    "LOCSYS_SCALE": 0.001,        # Location x/y (mm, as the dashboard map reads them) -> m
    "ZUPT_MAX_FLOW": 0.002,       # m per frame, "the camera sees no motion"
    # --- thread ---
    "IMU_TIMEOUT": 2.0,           # s without ImuSample before warning
    "SEQUENCER_MAX_AGE": 0.2,     # s, IMU samples older than this are fused without a frame
    "RECORD": False,              # log frames + inputs to runtime/vio_logs/ for scripts/vioReplay.py
    "RECORD_DIR": os.path.join("runtime", "vio_logs"),
}

# Nominal calibration for the stock BFMC car with a Camera Module 3 (standard
# lens) on the lores 512x270 stream. Replace it by running the calibration
# scripts: every value below is an estimate.
NOMINAL_CALIBRATION = {
    "image_size": [512, 270],
    "camera_matrix": [[394.0, 0.0, 256.0], [0.0, 394.0, 135.0], [0.0, 0.0, 1.0]],
    "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    "camera_height": 0.20,         # m above the ground
    "camera_pitch": math.radians(15.0),  # rad, positive = looking down
    "camera_roll": 0.0,            # rad
    "camera_x": 0.10,              # m, ahead of the rear axle
    "camera_y": 0.0,               # m, left of the centre line
    "camera_yaw": 0.0,             # rad, positive = looking left
    "wheelbase": 0.26,             # m
    "speed_scale": 0.001,          # CurrentSpeed (mm/s) -> m/s
    "steer_scale": math.radians(0.1),  # CurrentSteer (deci-degrees) -> rad
    "steer_sign": 1.0,             # +1 if a positive steer command turns left
    "imu_angle_scale": math.radians(1.0),  # ImuSample roll/pitch/yaw (degrees) -> rad
    "imu_yaw_sign": -1.0,          # BNO055 heading grows clockwise; VIO yaw counter-clockwise
    "imu_pitch_sign": 1.0,         # +1 if IMU pitch grows when the nose dips
    "imu_roll_sign": 1.0,
    "imu_time_offset": 0.0,        # s, added to ImuSample["t"] (scripts/vioReplay.py --calib-dt)
    "nominal": True,
}


def load_calibration(path=CALIBRATION_PATH):
    """Returns the calibration dict: NOMINAL_CALIBRATION overridden by the YAML
    file at path, if present. "nominal" is False only when the file exists."""
    calib = copy.deepcopy(NOMINAL_CALIBRATION)
    if path and os.path.exists(path):
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        calib.update(data)
        calib["nominal"] = False
    return calib


def save_calibration(updates, path=CALIBRATION_PATH):
    """Merges updates into the calibration file at path (creating it)."""
    import yaml

    data = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data.update(updates)
    data.pop("nominal", None)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True)


def camera_rotation(pitch, roll=0.0, yaw=0.0):
    """Rotation R_cv taking vehicle-frame vectors into the camera frame."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # camera axes for a camera looking forward-and-down along the vehicle x axis
    forward = np.array([cp, 0.0, -sp])
    down = np.array([-sp, 0.0, -cp])
    right = np.cross(down, forward)
    # yaw the camera about the vehicle z axis
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    forward, down, right = rz @ forward, rz @ down, rz @ right
    # roll the camera about its own optical axis
    cr, sr = math.cos(roll), math.sin(roll)
    right, down = cr * right + sr * down, -sr * right + cr * down
    return np.vstack([right, down, forward])


def camera_angles(rotation):
    """Inverse of camera_rotation: (pitch, roll, yaw) of a vehicle->camera rotation."""
    rotation = np.asarray(rotation, dtype=np.float64)
    forward = rotation[2]
    pitch = math.asin(max(-1.0, min(1.0, -forward[2])))
    yaw = math.atan2(forward[1], forward[0])
    unrolled = camera_rotation(pitch, 0.0, yaw)
    roll = math.atan2(rotation[0] @ unrolled[1], rotation[0] @ unrolled[0])
    return pitch, roll, yaw


def camera_pose(calib, pitch_delta=0.0, roll_delta=0.0):
    """(R_cv, t_v): rotation vehicle->camera and camera position in the vehicle frame."""
    rotation = camera_rotation(
        calib["camera_pitch"] + pitch_delta,
        calib["camera_roll"] + roll_delta,
        calib.get("camera_yaw", 0.0),
    )
    position = np.array([calib["camera_x"], calib.get("camera_y", 0.0), calib["camera_height"]])
    return rotation, position


def ground_to_image_homography(calib, pitch_delta=0.0, roll_delta=0.0):
    """3x3 homography mapping ground points (x, y, 1) in the vehicle frame to
    undistorted pixel coordinates."""
    rotation, position = camera_pose(calib, pitch_delta, roll_delta)
    K = np.asarray(calib["camera_matrix"], dtype=np.float64)
    G = K @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ position])
    return G / G[2, 2]


def image_to_ground_homography(calib, pitch_delta=0.0, roll_delta=0.0):
    """Inverse of ground_to_image_homography: undistorted pixels -> ground (m)."""
    H = np.linalg.inv(ground_to_image_homography(calib, pitch_delta, roll_delta))
    return H / H[2, 2]
