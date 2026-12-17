"""Planar (SE(2)) extended Kalman filter fusing the VIO inputs.

State: [x, y, yaw, v, omega, b]
    x, y   position of the rear axle in the odometry frame (m)
    yaw    heading, counter-clockwise (rad), wrapped to [-pi, pi)
    v      forward speed (m/s)
    omega  yaw rate (rad/s)
    b      offset of the IMU heading: imuYaw = yaw + b (rad)

Prediction: the speed and yaw rate relax towards the commanded speed and the
kinematic bicycle yaw rate (v * tan(steer) / wheelbase) with time constant
SPEED_TIME_CONSTANT. The commands are not measurements, so their process noise
is large; when no command is known, the velocities are held constant.
Updates: ground VO (speed + yaw rate), IMU heading, zero velocity, and
optionally an absolute LocSys position.
"""

import math

import numpy as np

from src.algorithms.vio.vioConfig import DEFAULT_CONFIG

X, Y, YAW, V, OMEGA, BIAS = range(6)
STATE_SIZE = 6


def wrap_angle(angle):
    """Wraps an angle (rad) to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class PlanarEKF:
    def __init__(self, config=None, wheelbase=0.26):
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)
        self.wheelbase = wheelbase
        self.reset()

    # ================================ STATE ============================================
    def reset(self, x=0.0, y=0.0, yaw=0.0, t=None):
        """Restarts the filter at the given pose, at rest. The IMU heading offset
        is re-learnt from the next IMU sample."""
        self.state = np.array([x, y, wrap_angle(yaw), 0.0, 0.0, 0.0])
        self.P = np.diag([1e-6, 1e-6, 1e-6, 1e-2, 1e-2, 1e-6])
        self.t = t
        self.imuInitialised = False
        self.imuRejects = 0

    def set_pose(self, x, y, yaw):
        """Moves the pose without forgetting velocities or the IMU offset."""
        imuYaw = self.state[YAW] + self.state[BIAS]
        self.state[X], self.state[Y], self.state[YAW] = x, y, wrap_angle(yaw)
        self.state[BIAS] = wrap_angle(imuYaw - self.state[YAW])
        self.P[np.ix_([X, Y, YAW], [X, Y, YAW])] = np.diag([1e-6, 1e-6, 1e-6])

    @property
    def pose(self):
        return float(self.state[X]), float(self.state[Y]), float(self.state[YAW])

    # ================================ PREDICTION =======================================
    def _motion(self, state, dt, speedCmd, steerCmd):
        x, y, yaw, v, omega, bias = state
        if speedCmd is not None:
            alpha = 1.0 - math.exp(-dt / max(self.cfg["SPEED_TIME_CONSTANT"], 1e-3))
            v = v + alpha * (speedCmd - v)
            if steerCmd is not None:
                omega = omega + alpha * (v * math.tan(steerCmd) / self.wheelbase - omega)
        # exact arc integration over dt (straight line when omega ~ 0)
        dyaw = omega * dt
        if abs(dyaw) > 1e-9:
            radius = v / omega
            x = x + radius * (math.sin(yaw + dyaw) - math.sin(yaw))
            y = y - radius * (math.cos(yaw + dyaw) - math.cos(yaw))
        else:
            x = x + v * dt * math.cos(yaw)
            y = y + v * dt * math.sin(yaw)
        return np.array([x, y, yaw + dyaw, v, omega, bias])

    def predict(self, t, speedCmd=None, steerCmd=None):
        """Propagates the state to time t. speedCmd (m/s) and steerCmd (rad,
        counter-clockwise positive) are the latest commands, or None."""
        if self.t is None:
            self.t = t
            return
        dt = t - self.t
        if dt <= 0.0:
            return  # late measurement: fuse it at the current time
        self.t = t

        newState = self._motion(self.state, dt, speedCmd, steerCmd)
        F = np.empty((STATE_SIZE, STATE_SIZE))
        eps = 1e-6
        for i in range(STATE_SIZE):
            shifted = self.state.copy()
            shifted[i] += eps
            F[:, i] = (self._motion(shifted, dt, speedCmd, steerCmd) - newState) / eps

        cfg = self.cfg
        Q = np.diag([
            cfg["Q_POSITION"] ** 2, cfg["Q_POSITION"] ** 2, cfg["Q_YAW"] ** 2,
            cfg["Q_SPEED"] ** 2, cfg["Q_YAW_RATE"] ** 2, cfg["Q_IMU_BIAS"] ** 2,
        ]) * dt
        self.state = newState
        self.state[YAW] = wrap_angle(self.state[YAW])
        self.P = F @ self.P @ F.T + Q

    # ================================ UPDATES ==========================================
    def _update(self, innovation, H, R, gate=None):
        """Standard EKF update. Returns False when rejected by the Mahalanobis gate."""
        S = H @ self.P @ H.T + R
        Sinv = np.linalg.inv(S)
        if gate is not None and float(innovation @ Sinv @ innovation) > gate:
            return False
        K = self.P @ H.T @ Sinv
        self.state = self.state + K @ innovation
        self.state[YAW] = wrap_angle(self.state[YAW])
        self.state[BIAS] = wrap_angle(self.state[BIAS])
        I_KH = np.eye(STATE_SIZE) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form, stays symmetric
        return True

    def update_vo(self, dx, dy, dyaw, dt, cov):
        """Fuses one ground-VO step (motion in the previous vehicle frame over dt)
        as a mean forward speed and yaw rate."""
        if dt <= 0.0:
            return False
        distance = math.copysign(math.hypot(dx, dy), dx)
        z = np.array([distance / dt, dyaw / dt])
        H = np.zeros((2, STATE_SIZE))
        H[0, V] = 1.0
        H[1, OMEGA] = 1.0
        cov = np.asarray(cov)
        R = np.diag([
            max(cov[0, 0] + cov[1, 1], 0.0) / dt ** 2 + self.cfg["R_VO_SPEED_MIN"] ** 2,
            max(cov[2, 2], 0.0) / dt ** 2 + self.cfg["R_VO_YAW_RATE_MIN"] ** 2,
        ])
        return self._update(z - H @ self.state, H, R)

    def update_imu_yaw(self, imuYaw):
        """Fuses an IMU heading (rad, counter-clockwise, arbitrary origin)."""
        if not self.imuInitialised:
            self.state[BIAS] = wrap_angle(imuYaw - self.state[YAW])
            self.P[BIAS, :] = 0.0
            self.P[:, BIAS] = 0.0
            self.P[BIAS, BIAS] = self.cfg["R_IMU_YAW"] ** 2
            self.imuInitialised = True
            return True
        H = np.zeros((1, STATE_SIZE))
        H[0, YAW] = 1.0
        H[0, BIAS] = 1.0
        innovation = np.array([wrap_angle(imuYaw - self.state[YAW] - self.state[BIAS])])
        R = np.array([[self.cfg["R_IMU_YAW"] ** 2]])
        if self._update(innovation, H, R, gate=self.cfg["IMU_GATE"]):
            self.imuRejects = 0
            return True
        self.imuRejects += 1
        if self.imuRejects >= self.cfg["IMU_GATE_MAX_REJECTS"]:
            # the IMU heading jumped (re-init, magnetic disturbance): adopt its new origin
            self.imuInitialised = False
            self.imuRejects = 0
            self.update_imu_yaw(imuYaw)
        return False

    def update_zero_velocity(self):
        """The car is known to be standing still."""
        H = np.zeros((2, STATE_SIZE))
        H[0, V] = 1.0
        H[1, OMEGA] = 1.0
        R = np.eye(2) * self.cfg["R_ZUPT"] ** 2
        return self._update(-H @ self.state, H, R)

    def update_position(self, x, y, sigma=None):
        """Fuses an absolute position (e.g. LocSys), gated against outliers."""
        sigma = self.cfg["R_LOCSYS"] if sigma is None else sigma
        H = np.zeros((2, STATE_SIZE))
        H[0, X] = 1.0
        H[1, Y] = 1.0
        innovation = np.array([x, y]) - H @ self.state
        return self._update(innovation, H, np.eye(2) * sigma ** 2, gate=self.cfg["LOCSYS_GATE"])
