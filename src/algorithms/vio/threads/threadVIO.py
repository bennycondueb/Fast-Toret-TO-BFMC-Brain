import time

from src.templates.threadwithstop import ThreadWithStop
from src.utils.messages.allMessages import (
    serialCamera,
    ImuSample,
    CurrentSpeed,
    CurrentSteer,
    Location,
    StateChange,
    VioPose,
    VioReset,
)
from src.utils.messages.messageHandlerSubscriber import messageHandlerSubscriber
from src.utils.messages.messageHandlerSender import messageHandlerSender
from src.utils.sharedFrameBuffer import NotifiedFrameReader
from src.statemachine.systemMode import SystemMode
from src.utils.logConfig import get_logger
from src.algorithms.vio.vioConfig import CALIBRATION_PATH, DEFAULT_CONFIG, load_calibration
from src.algorithms.vio.vioEstimator import VioEstimator
from src.algorithms.vio.vioRecorder import VioRecorder


class threadVIO(ThreadWithStop):
    """Planar visual-inertial odometry, active in modes with vio.thread.enabled.

    Fuses the lores camera frames (serialCamera), the NUCLEO IMU (ImuSample)
    and the speed/steer echoes (CurrentSpeed/CurrentSteer) into a planar pose,
    published on VioPose once per frame. VioReset restarts it at the origin or
    at a given pose. See src/algorithms/vio/vioEstimator.py for the fusion.

    Args:
        queuesList (dictionary of multiprocessing.queues.Queue): Dictionary of queues where the ID is the type of messages.
        debugging (bool, optional): A flag for debugging. Defaults to False.
        config (dict, optional): Overrides for vioConfig.DEFAULT_CONFIG.
        calibrationPath (str, optional): Calibration file, relative to the repo root.
    """

    def __init__(self, queuesList, debugging=False, config=None, calibrationPath=CALIBRATION_PATH):
        super(threadVIO, self).__init__(pause=0.005)
        self.queuesList = queuesList
        self.debugging = debugging
        self.logger = get_logger("VIO")
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)
        self.calib = load_calibration(calibrationPath)
        if self.calib["nominal"]:
            self.logger.warning(f"No VIO calibration at {calibrationPath}: using nominal values, the pose scale is not reliable")
        self.estimator = VioEstimator(self.calib, self.cfg)
        self.frameReader = NotifiedFrameReader()
        self.recorder = None
        self.active = False
        self.lastImuTime = None
        self.imuWarned = False
        self._init_subscribers()
        self._init_senders()

    def _init_subscribers(self):
        self.cameraSubscriber = messageHandlerSubscriber(self.queuesList, serialCamera, "lastOnly", True)
        self.imuSubscriber = messageHandlerSubscriber(self.queuesList, ImuSample, "fifo", True)
        self.speedSubscriber = messageHandlerSubscriber(self.queuesList, CurrentSpeed, "lastOnly", True)
        self.steerSubscriber = messageHandlerSubscriber(self.queuesList, CurrentSteer, "lastOnly", True)
        self.locationSubscriber = messageHandlerSubscriber(self.queuesList, Location, "lastOnly", True)
        self.resetSubscriber = messageHandlerSubscriber(self.queuesList, VioReset, "lastOnly", True)
        self.stateChangeSubscriber = messageHandlerSubscriber(self.queuesList, StateChange, "lastOnly", True)

    def _init_senders(self):
        self.poseSender = messageHandlerSender(self.queuesList, VioPose)

    # ================================ STATE CHANGE HANDLER ===============================
    def state_change_handler(self):
        message = self.stateChangeSubscriber.receive()
        if message is None:
            return
        try:
            enabled = bool(SystemMode[message].value.get("vio", {}).get("thread", {}).get("enabled", False))
        except KeyError:
            enabled = False
        if enabled and not self.active:
            self._activate()
        elif not enabled and self.active:
            self._deactivate()

    def _activate(self):
        self.estimator.reset()
        self.lastImuTime = time.monotonic()  # grace period before the missing-IMU warning
        self.imuWarned = False
        if self.cfg["RECORD"]:
            try:
                self.recorder = VioRecorder(self.cfg["RECORD_DIR"], self.calib)
                self.logger.info(f"Recording VIO inputs to {self.recorder.dir}")
            except OSError:
                self.logger.exception("Cannot start the VIO recording")
        self.active = True
        self.logger.info("VIO enabled")

    def _deactivate(self):
        self.active = False
        self._closeRecorder()
        self.logger.info("VIO disabled")

    def _closeRecorder(self):
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None

    # ================================ RUN ================================================
    def run(self):
        try:
            super(threadVIO, self).run()
        finally:
            self.frameReader.close()
            self._closeRecorder()

    def thread_work(self):
        # always drain every subscription, so the gateway's pipes never fill up
        notification = self.cameraSubscriber.receive()
        self._handleImu()
        self._handleCommands()
        self._handleReset()
        self._handleLocation()
        if not self.active:
            return

        self._checkImuAlive()
        if notification is None:
            if self.estimator.imuBuffer:
                now = time.monotonic()
                if self.recorder is not None:
                    self.recorder.value("flush", now, None)
                self.estimator.flush_stale_imu(now)
            return
        result = self.frameReader.read(notification)
        if result is None:
            return
        frame, wallTimestamp, _ = result
        t = notification.get("capture_ts")
        if t is None:
            # no sensor timestamp: convert the publish time (time.time()) to the monotonic clock
            t = time.monotonic() - (time.time() - wallTimestamp)

        if self.recorder is not None:
            self.recorder.frame(frame, t)
        try:
            status = self.estimator.add_frame(frame, t)
        except Exception:
            self.logger.exception("VIO failed on a frame, restarting the estimate")
            self.estimator.reset()
            return

        if self.poseSender.hasSubscribers():
            self.poseSender.send(self.estimator.pose_message(status))
        if self.debugging:
            x, y, yaw = self.estimator.ekf.pose
            self.logger.info(f"{status}: x={x:.3f} y={y:.3f} yaw={yaw:.3f}")

    # ================================ INPUTS =============================================
    def _handleImu(self):
        while True:
            sample = self.imuSubscriber.receive()
            if sample is None:
                return
            if not self.active:
                continue
            try:
                self.estimator.add_imu(sample)
            except (KeyError, TypeError, ValueError):
                continue
            self.lastImuTime = time.monotonic()
            if self.recorder is not None:
                self.recorder.imu(sample)

    def _handleCommands(self):
        speed = self.speedSubscriber.receive()
        if speed is not None:
            self.estimator.set_speed(speed)
            if self.active and self.recorder is not None:
                self.recorder.value("speed", time.monotonic(), speed)
        steer = self.steerSubscriber.receive()
        if steer is not None:
            self.estimator.set_steer(steer)
            if self.active and self.recorder is not None:
                self.recorder.value("steer", time.monotonic(), steer)

    def _handleReset(self):
        message = self.resetSubscriber.receive()
        if message is None or not self.active:
            return
        try:
            x, y, yaw = (float(message[key]) for key in ("x", "y", "yaw"))
        except (KeyError, TypeError, ValueError):
            self.estimator.reset()
            self.logger.info("VIO reset to the origin")
        else:
            self.estimator.set_pose(x, y, yaw)
            self.logger.info(f"VIO pose set to x={x} y={y} yaw={yaw}")
        if self.recorder is not None:
            self.recorder.value("reset", time.monotonic(), message)

    def _handleLocation(self):
        location = self.locationSubscriber.receive()
        if location is None or not self.active or not self.cfg["LOCSYS_ENABLED"]:
            return
        try:
            x = float(location["x"]) * self.cfg["LOCSYS_SCALE"]
            y = float(location["y"]) * self.cfg["LOCSYS_SCALE"]
        except (KeyError, TypeError, ValueError):
            return
        if not self.estimator.add_position(x, y) and self.debugging:
            self.logger.info(f"LocSys position ({x:.2f}, {y:.2f}) rejected by the gate")

    def _checkImuAlive(self):
        silence = time.monotonic() - self.lastImuTime
        if silence > self.cfg["IMU_TIMEOUT"] and not self.imuWarned:
            self.imuWarned = True
            self.logger.warning(
                f"No ImuSample for {silence:.1f} s: is the IMU enabled (ToggleImuData) and KL 15/30 set? "
                "VIO runs on camera and commands only."
            )
        elif silence <= self.cfg["IMU_TIMEOUT"] and self.imuWarned:
            self.imuWarned = False
            self.logger.info("ImuSample received again")

    # ================================ STOP ===============================================
    def stop(self):
        self.active = False
        super(threadVIO, self).stop()
