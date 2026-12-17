"""Tests for the planar EKF of the VIO (src/algorithms/vio/planarEKF.py)."""

import math

import numpy as np
import pytest

from src.algorithms.vio.planarEKF import BIAS, OMEGA, V, YAW, PlanarEKF, wrap_angle

DT = 1 / 30
SMALL_COV = np.diag([1e-8, 1e-8, 1e-8])


def test_wrap_angle():
    assert wrap_angle(0.0) == 0.0
    assert wrap_angle(math.pi + 0.1) == pytest.approx(-math.pi + 0.1)
    assert wrap_angle(-math.pi - 0.1) == pytest.approx(math.pi - 0.1)
    assert wrap_angle(4 * math.pi + 0.2) == pytest.approx(0.2)


def drive(ekf, steps, dx, dyaw, imuYaw=None):
    """Feeds `steps` VO measurements of a constant motion per frame."""
    for _ in range(steps):
        ekf.predict(ekf.t + DT)
        ekf.update_vo(dx, 0.0, dyaw, DT, SMALL_COV)
        if imuYaw is not None:
            ekf.update_imu_yaw(imuYaw(ekf))


def test_straight_line_from_vo():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    drive(ekf, 60, dx=0.02, dyaw=0.0)  # 0.6 m/s for 2 s
    x, y, yaw = ekf.pose
    assert x == pytest.approx(1.2, abs=0.05)
    assert y == pytest.approx(0.0, abs=1e-3)
    assert ekf.state[V] == pytest.approx(0.6, abs=0.01)


def test_constant_turn_from_vo_closes_a_circle():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    steps = 300
    drive(ekf, steps, dx=0.02, dyaw=2 * math.pi / steps)  # one full circle
    x, y, yaw = ekf.pose
    radius = 0.02 / (2 * math.pi / steps)
    assert ekf.state[OMEGA] == pytest.approx(2 * math.pi / steps / DT, rel=0.02)
    # after a full turn the car is back near the start (velocity ramp-up costs a little)
    assert math.hypot(x, y) < 0.05 * 2 * math.pi * radius


def test_yaw_wraps_around():
    ekf = PlanarEKF()
    ekf.reset(yaw=math.pi - 0.05, t=0.0)
    drive(ekf, 30, dx=0.01, dyaw=0.01)
    assert -math.pi <= ekf.pose[2] < math.pi
    assert ekf.pose[2] < 0  # crossed +pi into negative angles


def test_bicycle_model_predicts_without_vo():
    """With only commands, the filter follows the kinematic bicycle model."""
    ekf = PlanarEKF(wheelbase=0.26)
    ekf.reset(t=0.0)
    steer = math.radians(10)
    for k in range(1, 91):
        ekf.predict(k * DT, speedCmd=0.5, steerCmd=steer)
    assert ekf.state[V] == pytest.approx(0.5, abs=0.01)
    assert ekf.state[OMEGA] == pytest.approx(0.5 * math.tan(steer) / 0.26, abs=0.02)
    assert ekf.pose[1] > 0  # positive steer turns left


def test_imu_heading_corrects_vo_yaw_drift():
    """VO reports a slight false turn; the IMU says the heading is constant."""
    imuOffset = 1.0  # the IMU heading has its own arbitrary origin
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    drive(ekf, 150, dx=0.02, dyaw=0.002, imuYaw=lambda f: imuOffset)
    after5s = ekf.pose[2]
    assert after5s == pytest.approx(0.0, abs=0.05)  # VO alone would give 0.3 rad
    assert ekf.state[BIAS] == pytest.approx(imuOffset, abs=0.05)
    drive(ekf, 900, dx=0.02, dyaw=0.002, imuYaw=lambda f: imuOffset)
    # the heading error stays bounded (VO alone would be 1.8 rad off after 30 s more)
    assert abs(ekf.pose[2] - after5s) < 0.01


def test_imu_heading_jump_is_gated_then_adopted():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    drive(ekf, 10, dx=0.0, dyaw=0.0, imuYaw=lambda f: 0.0)
    assert not ekf.update_imu_yaw(1.5)  # a sudden 86 degree jump is rejected...
    assert ekf.pose[2] == pytest.approx(0.0, abs=1e-3)
    for _ in range(ekf.cfg["IMU_GATE_MAX_REJECTS"]):
        ekf.update_imu_yaw(1.5)
    # ...and, once persistent, absorbed into the offset instead of the heading
    assert ekf.state[BIAS] == pytest.approx(1.5, abs=1e-3)
    assert ekf.pose[2] == pytest.approx(0.0, abs=1e-3)


def test_zero_velocity_update_stops_drift():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    drive(ekf, 30, dx=0.02, dyaw=0.0)
    for k in range(30):
        ekf.predict(ekf.t + DT)
        ekf.update_zero_velocity()
    assert abs(ekf.state[V]) < 0.01
    x = ekf.pose[0]
    ekf.predict(ekf.t + 1.0)
    assert ekf.pose[0] == pytest.approx(x, abs=0.01)


def test_position_update_is_gated():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    drive(ekf, 30, dx=0.02, dyaw=0.0)
    assert not ekf.update_position(50.0, 50.0)  # far outlier
    assert ekf.update_position(ekf.pose[0] + 0.05, 0.0)


def test_late_measurements_do_not_rewind_time():
    ekf = PlanarEKF()
    ekf.reset(t=1.0)
    ekf.predict(2.0)
    ekf.predict(1.5)
    assert ekf.t == 2.0


def test_set_pose_keeps_imu_reference():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    ekf.update_imu_yaw(0.7)
    ekf.set_pose(1.0, 2.0, 0.5)
    assert ekf.pose == pytest.approx((1.0, 2.0, 0.5))
    assert ekf.update_imu_yaw(0.7)  # same IMU heading: no rejection
    assert ekf.pose[2] == pytest.approx(0.5, abs=1e-3)


def test_covariance_stays_symmetric_positive():
    ekf = PlanarEKF()
    ekf.reset(t=0.0)
    drive(ekf, 100, dx=0.02, dyaw=0.01, imuYaw=lambda f: f.pose[2] + 0.3)
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0)
    assert ekf.P[YAW, YAW] > 0
