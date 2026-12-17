"""Tests for the ground-plane visual odometry (src/algorithms/vio/groundVO.py).

Frames are rendered synthetically: a random texture lies on the ground plane and
the nominal camera calibration maps every image pixel onto it, for a vehicle at
a known pose. The VO must recover the known motion between two such frames.
"""

import math

import cv2
import numpy as np
import pytest

from src.algorithms.vio.groundVO import GroundVO, fit_rigid_2d, ransac_rigid_2d
from src.algorithms.vio.vioConfig import (
    NOMINAL_CALIBRATION,
    ground_to_image_homography,
    image_to_ground_homography,
)
from tests.vio_synthetic import make_texture, render


@pytest.fixture(scope="module")
def texture():
    return make_texture()


@pytest.fixture(scope="module")
def calib():
    return dict(NOMINAL_CALIBRATION)


def test_homography_round_trip(calib):
    G = ground_to_image_homography(calib)
    H = image_to_ground_homography(calib)
    ground = np.array([[0.5, 0.0, 1.0], [1.0, 0.3, 1.0], [0.3, -0.2, 1.0]])
    pixels = ground @ G.T
    pixels /= pixels[:, 2:3]
    back = pixels @ H.T
    back /= back[:, 2:3]
    np.testing.assert_allclose(back, ground, atol=1e-9)
    # straight ahead projects onto the image's vertical centre line
    assert pixels[0, 0] == pytest.approx(calib["camera_matrix"][0][2])
    # points to the left of the car appear on the left of the image
    assert pixels[1, 0] < pixels[0, 0]


def test_fit_rigid_2d_recovers_transform():
    rng = np.random.default_rng(0)
    src = rng.random((20, 2))
    theta, t = 0.3, np.array([0.1, -0.2])
    c, s = math.cos(theta), math.sin(theta)
    dst = src @ np.array([[c, -s], [s, c]]).T + t
    fitTheta, fitT = fit_rigid_2d(src, dst)
    assert fitTheta == pytest.approx(theta)
    np.testing.assert_allclose(fitT, t, atol=1e-12)


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(0)
    src = rng.random((60, 2))
    theta, t = -0.05, np.array([0.02, 0.01])
    c, s = math.cos(theta), math.sin(theta)
    dst = src @ np.array([[c, -s], [s, c]]).T + t
    dst[:15] += rng.random((15, 2)) * 0.5  # 25 % gross outliers
    fitTheta, fitT, inliers = ransac_rigid_2d(src, dst, threshold=0.005, iterations=100)
    assert fitTheta == pytest.approx(theta, abs=1e-9)
    np.testing.assert_allclose(fitT, t, atol=1e-9)
    assert not inliers[:15].any() and inliers[15:].all()


@pytest.mark.parametrize(
    "motion",
    [
        (0.02, 0.0, 0.0),        # straight, 0.6 m/s at 30 fps
        (0.015, 0.002, 0.03),    # turning left
        (0.015, -0.002, -0.03),  # turning right
        (-0.01, 0.0, 0.0),       # reversing
    ],
)
def test_feature_vo_recovers_planar_motion(texture, calib, motion):
    vo = GroundVO(calib)
    assert vo.process(render(texture, calib, 0.0, 0.0, 0.0), t=0.0) is None
    result = vo.process(render(texture, calib, *motion), t=1 / 30)
    assert result is not None
    assert result.method == "features"
    assert result.dx == pytest.approx(motion[0], abs=1e-3)
    assert result.dy == pytest.approx(motion[1], abs=1e-3)
    assert result.dyaw == pytest.approx(motion[2], abs=2e-3)
    assert result.dt == pytest.approx(1 / 30)
    assert np.all(np.diag(result.cov) > 0)


def test_feature_vo_chains_over_many_frames(texture, calib):
    """Integrating 30 steps of a constant arc stays close to the true end pose."""
    vo = GroundVO(calib)
    step = (0.02, 0.0, 0.02)
    x = y = yaw = 0.0
    estX = estY = estYaw = 0.0
    vo.process(render(texture, calib, x, y, yaw), t=0.0)
    for k in range(1, 31):
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, yaw = x + c * step[0] - s * step[1], y + s * step[0] + c * step[1], yaw + step[2]
        result = vo.process(render(texture, calib, x, y, yaw), t=k / 30)
        assert result is not None
        c, s = math.cos(estYaw), math.sin(estYaw)
        estX, estY = estX + c * result.dx - s * result.dy, estY + s * result.dx + c * result.dy
        estYaw += result.dyaw
    assert math.hypot(estX - x, estY - y) < 0.02  # < 3.5 % of 0.6 m
    assert estYaw == pytest.approx(yaw, abs=0.02)


def test_ecc_fallback_recovers_motion(texture, calib):
    vo = GroundVO(calib, {"MIN_INLIERS": 10_000})  # make the feature path always fail
    vo.process(render(texture, calib, 0.0, 0.0, 0.0), t=0.0)
    motion = (0.02, 0.0, 0.02)
    result = vo.process(render(texture, calib, *motion), t=1 / 30, prior=(0.015, 0.0, 0.0))
    assert result is not None
    assert result.method == "ecc"
    assert result.dx == pytest.approx(motion[0], abs=3e-3)
    assert result.dy == pytest.approx(motion[1], abs=3e-3)
    assert result.dyaw == pytest.approx(motion[2], abs=5e-3)


def test_textureless_ground_gives_no_measurement(calib):
    vo = GroundVO(calib)
    width, height = calib["image_size"]
    blank = np.full((height, width), 90, np.uint8)
    assert vo.process(blank, t=0.0) is None
    assert vo.process(blank, t=1 / 30) is None


def test_bgr_frames_are_accepted(texture, calib):
    vo = GroundVO(calib)
    first = cv2.cvtColor(render(texture, calib, 0.0, 0.0, 0.0), cv2.COLOR_GRAY2BGR)
    second = cv2.cvtColor(render(texture, calib, 0.01, 0.0, 0.0), cv2.COLOR_GRAY2BGR)
    vo.process(first, t=0.0)
    result = vo.process(second, t=1 / 30)
    assert result is not None and result.dx == pytest.approx(0.01, abs=1e-3)


def test_wrong_frame_size_is_rejected(calib):
    vo = GroundVO(calib)
    with pytest.raises(ValueError):
        vo.process(np.zeros((100, 100), np.uint8), t=0.0)
