import time

from src.templates.threadwithstop import ThreadWithStop
from src.utils.messages.allMessages import (
    serialCamera,
    StateChange,
    SteerMotor,
    SpeedMotor,
    LaneKeeping,
    LaneState,
    LaneDetectorConfig,
)
from src.utils.messages.messageHandlerSubscriber import messageHandlerSubscriber
from src.utils.messages.messageHandlerSender import messageHandlerSender
from src.utils.sharedFrameBuffer import NotifiedFrameReader
from src.statemachine.systemMode import SystemMode
from src.utils.logConfig import get_logger
from src.algorithms.laneKeeping.laneDetector import DEFAULT_CONFIG, PID, LaneTracker, nextSpeed, sanitizeConfig


# stop the car when no new frame was processed for this long while active
FRAME_TIMEOUT_S = 0.5


def _clampSpeed(speed, cfg):
    return max(cfg["SPEED_MIN"], min(cfg["BASE_SPEED"], speed))


class threadLaneKeeping(ThreadWithStop):
    """Keeps the car between the lane lines while the system is in a mode with
    lane_keeping.thread.enabled (AUTO).

    Reads lores frames announced on serialCamera, computes the lane centre error
    and sends SteerMotor / SpeedMotor (forwarded to the NUCLEO by threadWrite,
    which requires KL 30). The error is also published on LaneKeeping.

    Args:
        queuesList (dictionary of multiprocessing.queues.Queue): Dictionary of queues where the ID is the type of messages.
        debugging (bool, optional): A flag for debugging. Defaults to False.
        config (dict, optional): Overrides for laneDetector.DEFAULT_CONFIG.
    """

    def __init__(self, queuesList, debugging=False, config=None):
        super(threadLaneKeeping, self).__init__(pause=0.01)
        self.queuesList = queuesList
        self.debugging = debugging
        self.logger = get_logger("Lane Keeping")
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)
        self.pid = PID(
            self.cfg["KP"], self.cfg["KI"], self.cfg["KD"],
            -self.cfg["STEER_LIMIT"], self.cfg["STEER_LIMIT"],
        )
        self.tracker = LaneTracker(self.cfg)
        self.frameReader = NotifiedFrameReader()
        self.active = False
        self.speed = self.cfg["SPEED_MIN"]
        self.missedFrames = 0
        self.clock = time.monotonic  # injectable for tests
        self.lastTimestamp = None
        self.lastFrameTime = self.clock()
        self.halted = False
        self.lastSent = {"speed": None, "steer": None}
        self.laneState = None
        self._init_subscribers()
        self._init_senders()

    def _init_subscribers(self):
        self.cameraSubscriber = messageHandlerSubscriber(self.queuesList, serialCamera, "lastOnly", True)
        self.stateChangeSubscriber = messageHandlerSubscriber(self.queuesList, StateChange, "lastOnly", True)
        self.configSubscriber = messageHandlerSubscriber(self.queuesList, LaneDetectorConfig, "lastOnly", True)

    def _init_senders(self):
        self.steerSender = messageHandlerSender(self.queuesList, SteerMotor)
        self.speedSender = messageHandlerSender(self.queuesList, SpeedMotor)
        self.laneKeepingSender = messageHandlerSender(self.queuesList, LaneKeeping)
        self.laneStateSender = messageHandlerSender(self.queuesList, LaneState)

    # ================================ SENDING ============================================
    def _send(self, kind, value, force=False):
        """Send speed/steer as an int string, only when the value changed."""
        value = int(round(value))
        if force or self.lastSent[kind] != value:
            sender = self.speedSender if kind == "speed" else self.steerSender
            sender.send(str(value))
            self.lastSent[kind] = value

    def _stopCar(self):
        self._send("speed", 0, force=True)
        self._send("steer", 0, force=True)

    # ================================ STATE CHANGE HANDLER ===============================
    def state_change_handler(self):
        message = self.stateChangeSubscriber.receive()
        if message is None:
            return
        try:
            modeDict = SystemMode[message].value.get("lane_keeping", {}).get("thread", {})
            enabled = bool(modeDict.get("enabled", False))
        except KeyError:
            enabled = False
        if enabled and not self.active:
            self._resetControl()
            self.active = True
            self.logger.info("Lane keeping enabled")
        elif not enabled and self.active:
            self.active = False
            self._stopCar()
            self._resetControl()
            self.logger.info("Lane keeping disabled")

    def _setLaneState(self, state):
        """Publish the lane state when it changes, and log entering/leaving recovery."""
        if state == self.laneState:
            return
        recovering = state.startswith(("LEFT_ONLY", "RIGHT_ONLY"))
        wasRecovering = self.laneState is not None and self.laneState.startswith(("LEFT_ONLY", "RIGHT_ONLY"))
        if recovering and not wasRecovering:
            self.logger.warning(f"Only one lane line visible ({state}): recovery at reduced speed")
        elif wasRecovering and not recovering:
            self.logger.info(f"Lane recovery ended ({state})")
        self.laneState = state
        self.laneStateSender.send(state)

    def _resetControl(self):
        self.pid.reset()
        self.tracker.reset()
        self.speed = self.cfg["SPEED_MIN"]
        self.missedFrames = 0
        self.lastTimestamp = None
        self.lastFrameTime = self.clock()
        self.halted = False
        self.lastSent = {"speed": None, "steer": None}

    def _haltForLoss(self, reason):
        """Stop the car and centre the wheels once after the lane or the frame stream was lost.

        Control resumes from SPEED_MIN when lanes or frames come back.
        """
        self._setLaneState("NONE")
        if self.halted:
            return
        self.logger.warning(f"{reason}, stopping")
        self._stopCar()
        self.pid.reset()
        self.tracker.reset()
        self.speed = self.cfg["SPEED_MIN"]
        self.lastTimestamp = None
        self.halted = True

    def _checkStaleStream(self):
        if self.clock() - self.lastFrameTime > FRAME_TIMEOUT_S:
            self._haltForLoss(f"No camera frame for more than {FRAME_TIMEOUT_S} s")

    # ================================ RUN ================================================
    def run(self):
        try:
            super(threadLaneKeeping, self).run()
        finally:
            self.frameReader.close()

    def _applyConfigUpdate(self):
        """Apply a live config from the dashboard's lane debug panel (not persisted)."""
        update = self.configSubscriber.receive()
        if update is None:
            return
        self.cfg = sanitizeConfig(update, self.cfg)
        self.pid.kp = self.cfg["KP"]
        self.pid.ki = self.cfg["KI"]
        self.pid.kd = self.cfg["KD"]
        self.pid.outMin = -self.cfg["STEER_LIMIT"]
        self.pid.outMax = self.cfg["STEER_LIMIT"]
        self.pid.reset()
        self.tracker.setConfig(self.cfg)
        self.speed = _clampSpeed(self.speed, self.cfg)
        self.logger.info(f"Lane keeping config updated: {self.cfg}", extra={"file_only": True})

    def thread_work(self):
        self._applyConfigUpdate()
        # always drain the notifications, so the gateway's pipe never fills up
        notification = self.cameraSubscriber.receive()
        if not self.active:
            return
        result = None if notification is None else self.frameReader.read(notification)
        if result is None:
            self._checkStaleStream()
            return
        frame, timestamp, _ = result
        self.lastFrameTime = self.clock()

        lane = self.tracker.update(frame)
        if lane is None:
            self._setLaneState("NONE")
            self.missedFrames += 1
            if self.missedFrames >= self.cfg["MAX_MISSED_FRAMES"]:
                self._haltForLoss("Lane lost")
            return
        self.missedFrames = 0
        self.halted = False

        dt = 0.05 if self.lastTimestamp is None else timestamp - self.lastTimestamp
        self.lastTimestamp = timestamp
        steer = self.cfg["STEER_SIGN"] * self.pid(lane["error"], dt)
        self.speed = nextSpeed(self.speed, lane["error"], self.cfg)
        if lane["state"] != "BOTH":
            # one line only: the car is likely outside the lane. The error already
            # points back across the visible line; go slowly while recovering.
            self.speed = min(self.speed, self.cfg["RECOVERY_SPEED"])
        self._setLaneState(lane["state"] + ("_OUTSIDE" if lane["outside"] else ""))

        self._send("steer", steer)
        self._send("speed", self.speed)
        self.laneKeepingSender.send(int(round(lane["error"])))
        if self.debugging:
            self.logger.info(f"error={lane['error']:.1f} steer={steer:.0f} speed={self.speed}")

    # ================================ STOP ===============================================
    def stop(self):
        if self.active:
            self.active = False
            self._stopCar()
        super(threadLaneKeeping, self).stop()
