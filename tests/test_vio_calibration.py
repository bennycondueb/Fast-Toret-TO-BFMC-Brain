"""Tests for the VIO calibration geometry (vioConfig + scripts/vioCalibrateGround.py)."""

import math

import cv2
import numpy as np
import pytest

from scripts.vioCalibrateGround import solve_ground_pose
from src.algorithms.vio.vioConfig import (
    NOMINAL_CALIBRATION,
    camera_angles,
    camera_pose,
    camera_rotation,
    load_calibration,
    save_calibration,
)


@pytest.mark.parametrize(
    "pitch,roll,yaw",
    [(0.26, 0.0, 0.0), (0.4, 0.05, -0.1), (0.1, -0.08, 0.2), (1.0, 0.3, 0.6)],
)
def test_camera_angles_inverts_camera_rotation(pitch, roll, yaw):
    rotation = camera_rotation(pitch, roll, yaw)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert camera_angles(rotation) == pytest.approx((pitch, roll, yaw))


def test_camera_looks_forward_and_down():
    rotation = camera_rotation(math.radians(20))
    forward = rotation[2]
    assert forward[0] > 0 and forward[2] < 0
    assert rotation[0] @ np.array([0.0, -1.0, 0.0]) == pytest.approx(1.0)  # image right = vehicle right


@pytest.mark.parametrize("centre", [(0.55, 0.0), (0.45, 0.12), (0.7, -0.1)])
@pytest.mark.parametrize("orientation", [0, 1, 3])
def test_ground_pose_recovers_camera_mounting(centre, orientation):
    truth = dict(NOMINAL_CALIBRATION)
    truth.update(camera_height=0.215, camera_pitch=math.radians(17), camera_roll=math.radians(0.8),
                 camera_yaw=math.radians(-1.5), camera_x=0.12, camera_y=0.01)
    pattern, square = (9, 6), 0.025
    K = np.asarray(truth["camera_matrix"])
    dist = np.zeros(5)

    # board corners on the ground, in one of the axis-aligned orientations
    cols, rows = pattern
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float64)
    offsets = (grid - [(cols - 1) / 2, (rows - 1) / 2]) * square
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][orientation]
    ground = offsets @ np.array([[c, -s], [s, c]]).T + centre
    rotation, position = camera_pose(truth)
    rvec, _ = cv2.Rodrigues(rotation)
    tvec = -rotation @ position
    corners, _ = cv2.projectPoints(np.column_stack([ground, np.zeros(len(ground))]), rvec, tvec, K, dist)

    params, rms = solve_ground_pose(corners.astype(np.float32), pattern, square, np.array(centre), K, dist)
    assert rms < 0.01
    for key in ("camera_height", "camera_pitch", "camera_roll", "camera_yaw", "camera_x", "camera_y"):
        assert params[key] == pytest.approx(truth[key], abs=1e-4), key


def test_calibration_file_round_trip(tmp_path):
    path = tmp_path / "vio" / "calibration.yaml"
    assert load_calibration(str(path))["nominal"] is True
    save_calibration({"camera_height": 0.3}, str(path))
    save_calibration({"wheelbase": 0.27}, str(path))
    calib = load_calibration(str(path))
    assert calib["nominal"] is False
    assert calib["camera_height"] == 0.3 and calib["wheelbase"] == 0.27
    assert calib["camera_matrix"] == NOMINAL_CALIBRATION["camera_matrix"]  # defaults kept
