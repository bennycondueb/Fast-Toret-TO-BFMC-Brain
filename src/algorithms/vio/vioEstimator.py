"""Runs ground VO and the planar EKF together on timestamped inputs.

This is the part of threadVIO that does not depend on messaging, so
scripts/vioReplay.py replays recorded logs through exactly the same logic.

All times are time.monotonic() seconds: ImuSample["t"] (plus the calibrated
imu_time_offset) and the camera's capture_ts. IMU samples are buffered and
fused in time order with the frames: a sample is fused just before the first
frame taken after it, or on its own once it is older than SEQUENCER_MAX_AGE
(e.g. while no frames arrive).
"""

import math
from collections import deque

from src.algorithms.vio.groundVO import GroundVO
from src.algorithms.vio.planarEKF import OMEGA, V, PlanarEKF
from src.algorithms.vio.vioConfig import DEFAULT_CONFIG


class VioEstimator:
    def __init__(self, calib, config=None):
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)
        self.calib = calib
        self.vo = GroundVO(calib, self.cfg)
        self.ekf = PlanarEKF(self.cfg, wheelbase=calib["wheelbase"])
        self.speedCmd = None   # m/s
        self.steerCmd = None   # rad, counter-clockwise positive
        self.lastVo = None
        self.reset()

    # ================================ CONTROL ==========================================
    def reset(self, x=0.0, y=0.0, yaw=0.0):
        """Restarts odometry at (x, y, yaw) in the odometry frame."""
        self.ekf.reset(x, y, yaw)
        self.vo.reset()
        self.imuBuffer = deque()
        self.attitudeRef = None   # IMU (pitch, roll) at reset: the calibration attitude
        self.attitude = None      # latest IMU (pitch, roll)
        self.lastVo = None

    def set_pose(self, x, y, yaw):
        """Moves the current pose (e.g. onto the map) without restarting."""
        self.ekf.set_pose(x, y, yaw)

    def set_speed(self, value):
        """CurrentSpeed value (mm/s) -> commanded speed."""
        self.speedCmd = float(value) * self.calib["speed_scale"]

    def set_steer(self, value):
        """CurrentSteer value (deci-degrees) -> commanded steering angle."""
        self.steerCmd = float(value) * self.calib["steer_scale"] * self.calib["steer_sign"]

    # ================================ INPUTS ===========================================
    def add_imu(self, sample):
        """Buffers an ImuSample dict ({"roll", "pitch", "yaw", ..., "t"})."""
        scale = self.calib["imu_angle_scale"]
        t = float(sample["t"]) + self.calib["imu_time_offset"]
        yaw = self.calib["imu_yaw_sign"] * float(sample["yaw"]) * scale
        pitch = self.calib["imu_pitch_sign"] * float(sample["pitch"]) * scale
        roll = self.calib["imu_roll_sign"] * float(sample["roll"]) * scale
        self.imuBuffer.append((t, yaw, pitch, roll))

    def _fuse_imu_until(self, t):
        while self.imuBuffer and self.imuBuffer[0][0] <= t:
            imuT, yaw, pitch, roll = self.imuBuffer.popleft()
            self.ekf.predict(imuT, self.speedCmd, self.steerCmd)
            self.ekf.update_imu_yaw(yaw)
            self.attitude = (pitch, roll)
            if self.attitudeRef is None:
                self.attitudeRef = self.attitude

    def flush_stale_imu(self, now):
        """Fuses buffered IMU samples older than SEQUENCER_MAX_AGE."""
        self._fuse_imu_until(now - self.cfg["SEQUENCER_MAX_AGE"])

    def add_position(self, x, y):
        """Absolute position in the odometry frame (e.g. LocSys, once the
        odometry frame was aligned to the map with set_pose)."""
        return self.ekf.update_position(x, y)

    def add_frame(self, frame, t):
        """Processes one camera frame taken at t. Returns the status string:
        "features" / "ecc" (VO measurement fused) or "predict" (none)."""
        self._fuse_imu_until(t)

        pitchDelta = rollDelta = 0.0
        if self.attitude is not None and self.attitudeRef is not None:
            pitchDelta = self.attitude[0] - self.attitudeRef[0]
            rollDelta = self.attitude[1] - self.attitudeRef[1]

        prior = None
        if self.vo.prevT is not None and t > self.vo.prevT:
            dt = t - self.vo.prevT
            prior = (self.ekf.state[V] * dt, 0.0, self.ekf.state[OMEGA] * dt)

        result = self.vo.process(frame, t, pitchDelta, rollDelta, prior)
        self.ekf.predict(t, self.speedCmd, self.steerCmd)
        self.lastVo = result
        if result is None:
            return "predict"

        self.ekf.update_vo(result.dx, result.dy, result.dyaw, result.dt, result.cov)
        standingStill = (
            self.speedCmd == 0.0
            and math.hypot(result.dx, result.dy) < self.cfg["ZUPT_MAX_FLOW"]
            and abs(result.dyaw) < self.cfg["ZUPT_MAX_FLOW"]
        )
        if standingStill:
            self.ekf.update_zero_velocity()
        return result.method

    # ================================ OUTPUT ===========================================
    def pose_message(self, status):
        """Value of the VioPose message."""
        state = self.ekf.state
        return {
            "x": round(float(state[0]), 4),
            "y": round(float(state[1]), 4),
            "yaw": round(float(state[2]), 4),
            "v": round(float(state[3]), 4),
            "omega": round(float(state[4]), 4),
            "cov_diag": [float(f"{value:.3g}") for value in self.ekf.P.diagonal()[:3]],
            "t": self.ekf.t,
            "status": status,
        }
