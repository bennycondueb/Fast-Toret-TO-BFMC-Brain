"""Tests for threadVIO: mode handling, input routing, pose publishing, resets,
and that a recorded log replays (scripts/vioReplay.py) to the same pose.

The gateway is not running: subscribers and the frame reader are replaced by
fakes fed directly, and frames are rendered from a synthetic textured ground.
"""

import math
import os
from multiprocessing import Queue
from unittest.mock import MagicMock

import numpy as np
import pytest

from scripts.vioReplay import replay
from src.algorithms.vio.threads.threadVIO import threadVIO
from src.algorithms.vio.vioConfig import load_calibration
from tests.vio_synthetic import make_texture, render

SUBSCRIBERS = ("cameraSubscriber", "imuSubscriber", "speedSubscriber", "steerSubscriber",
               "locationSubscriber", "resetSubscriber", "stateChangeSubscriber")
DT = 1 / 30


class FakeSubscriber:
    def __init__(self):
        self.items = []

    def receive(self):
        return self.items.pop(0) if self.items else None


class FakeFrameReader:
    """Returns the frame carried inside the fake notification."""

    def read(self, notification):
        return notification["frame"], notification["timestamp"], notification["seq"]

    def close(self):
        pass


@pytest.fixture(scope="module")
def texture():
    return make_texture()


def make_thread(tmp_path, config=None):
    queues = {name: Queue() for name in ("Critical", "Warning", "General", "Config")}
    th = threadVIO(queues, config=config, calibrationPath=str(tmp_path / "missing.yaml"))
    for name in SUBSCRIBERS:
        setattr(th, name, FakeSubscriber())
    th.frameReader = FakeFrameReader()
    th.poseSender = MagicMock()
    th.poseSender.hasSubscribers.return_value = True
    return th


@pytest.fixture
def vio(tmp_path):
    th = make_thread(tmp_path)
    yield th
    th._closeRecorder()


def push_frame(th, texture, pose, t, seq, captureTs=True):
    notification = {"frame": render(texture, th.calib, *pose), "timestamp": t, "seq": seq}
    if captureTs:
        notification["capture_ts"] = t
    th.cameraSubscriber.items.append(notification)


def set_mode(th, mode):
    th.stateChangeSubscriber.items.append(mode)
    th.state_change_handler()


def drive_forward(th, texture, steps, step=0.02, t0=100.0, imu=False):
    for k in range(steps):
        t = t0 + k * DT
        if imu and k % 5 == 0:
            th.imuSubscriber.items.append(
                {"roll": 0.0, "pitch": 0.0, "yaw": 30.0, "accelx": 0.0, "accely": 0.0, "accelz": 9.8, "t": t - 0.001}
            )
        push_frame(th, texture, (k * step, 0.0, 0.0), t, k + 1)
        th.thread_work()


def last_pose(th):
    return th.poseSender.send.call_args[0][0]


def test_inactive_thread_drains_inputs_and_publishes_nothing(vio, texture):
    push_frame(vio, texture, (0, 0, 0), 1.0, 1)
    vio.imuSubscriber.items.append({"roll": 0, "pitch": 0, "yaw": 0, "t": 1.0})
    vio.thread_work()
    assert not vio.cameraSubscriber.items and not vio.imuSubscriber.items
    vio.poseSender.send.assert_not_called()


def test_mode_enables_and_disables_vio(vio):
    set_mode(vio, "AUTO")
    assert vio.active
    set_mode(vio, "STOP")
    assert not vio.active
    set_mode(vio, "MANUAL")
    assert vio.active


def test_publishes_pose_while_driving(vio, texture):
    set_mode(vio, "AUTO")
    drive_forward(vio, texture, 16, imu=True)
    pose = last_pose(vio)
    assert pose["status"] == "features"
    assert pose["x"] == pytest.approx(0.3, abs=0.02)
    assert pose["y"] == pytest.approx(0.0, abs=0.01)
    assert pose["yaw"] == pytest.approx(0.0, abs=0.01)
    assert pose["v"] == pytest.approx(0.6, abs=0.05)
    assert set(pose) == {"x", "y", "yaw", "v", "omega", "cov_diag", "t", "status"}


def test_frames_without_capture_ts_use_the_publish_time(vio, texture):
    set_mode(vio, "AUTO")
    import time

    now = time.time()
    for k in range(3):
        push_frame(vio, texture, (k * 0.02, 0.0, 0.0), now + k * DT, k + 1, captureTs=False)
        vio.thread_work()
    assert last_pose(vio)["status"] == "features"


def test_reset_to_pose_and_to_origin(vio, texture):
    set_mode(vio, "AUTO")
    drive_forward(vio, texture, 5)
    vio.resetSubscriber.items.append({"x": 1.0, "y": 2.0, "yaw": 0.5})
    vio.thread_work()
    assert vio.estimator.ekf.pose == pytest.approx((1.0, 2.0, 0.5))
    vio.resetSubscriber.items.append({})
    vio.thread_work()
    assert vio.estimator.ekf.pose == pytest.approx((0.0, 0.0, 0.0))


def test_malformed_imu_samples_are_ignored(vio):
    set_mode(vio, "AUTO")
    vio.imuSubscriber.items.extend([{"yaw": "x"}, "garbage", {"roll": 0, "pitch": 0, "yaw": 5, "t": 1.0}])
    vio.thread_work()
    # only the valid sample was used: no frame came, so it was fused on its own
    assert vio.estimator.ekf.imuInitialised
    assert not vio.estimator.imuBuffer


def test_speed_and_steer_commands_are_converted(vio):
    vio.speedSubscriber.items.append(250.0)   # mm/s
    vio.steerSubscriber.items.append(-150.0)  # deci-degrees
    vio.thread_work()
    assert vio.estimator.speedCmd == pytest.approx(0.25)
    assert vio.estimator.steerCmd == pytest.approx(math.radians(-15) * vio.calib["steer_sign"])


def test_recorded_log_replays_to_the_same_pose(tmp_path, texture):
    th = make_thread(tmp_path, {"RECORD": True, "RECORD_DIR": str(tmp_path / "logs")})
    set_mode(th, "AUTO")
    th.speedSubscriber.items.append(600.0)
    drive_forward(th, texture, 12, imu=True)
    livePose = th.estimator.ekf.pose  # the replay's trajectory ends at the last frame
    th.imuSubscriber.items.append({"roll": 0, "pitch": 0, "yaw": 30.0, "t": 0.0})
    th.thread_work()  # no frame: the stale IMU sample is flushed and logged
    logDir = th.recorder.dir
    set_mode(th, "STOP")  # closes the recording

    assert os.path.exists(os.path.join(logDir, "calibration.yaml"))
    assert len(os.listdir(os.path.join(logDir, "frames"))) == 12
    trajectory, voRates, imuYaws = replay(logDir, load_calibration(os.path.join(logDir, "calibration.yaml")))
    assert len(trajectory) == 12 and len(imuYaws) == 4
    # the replay reproduces the live estimate exactly (lossless frames, same inputs and order)
    np.testing.assert_allclose(trajectory[-1][1:4], livePose, atol=1e-9)
