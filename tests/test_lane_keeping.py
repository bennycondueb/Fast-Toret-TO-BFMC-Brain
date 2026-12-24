"""Unit tests for lane detection, speed ramp and PID used by lane keeping."""

import math
import queue

import cv2
import numpy as np
import pytest

from src.algorithms.laneKeeping.laneDetector import (
    CONFIG_RANGES,
    DEFAULT_CONFIG,
    LaneTracker,
    PID,
    RESULT_KEYS,
    _expectedHalfWidth,
    _sliceEdges,
    detectLane,
    drawLaneOverlay,
    nextSpeed,
    sanitizeConfig,
)
from src.algorithms.laneKeeping.threads import threadLaneKeeping as threadLaneKeepingModule
from src.algorithms.laneKeeping.threads.threadLaneKeeping import threadLaneKeeping
from src.statemachine.systemMode import SystemMode

HEIGHT, WIDTH = 270, 512

# ---- fixture geometry, derived from DEFAULT_CONFIG so re-tuning does not break the tests ----
CFG = DEFAULT_CONFIG
STRIPE = 10                                                    # _frame stripe width
Y_EVAL = CFG["SCAN_Y"] + (CFG["SCAN_HEIGHT"] - 1) / 2.0       # row where lines are evaluated
HALF = _expectedHalfWidth(Y_EVAL, CFG)                         # half lane width in the band
CENTRE = (WIDTH - 1) / 2.0                                     # image centre column
# stripes starting at LEFT/RIGHT have centres LEFT_C/RIGHT_C, symmetric around CENTRE
LEFT = int(round(CENTRE - HALF - (STRIPE - 1) / 2.0))
RIGHT = int(round(CENTRE + HALF - (STRIPE - 1) / 2.0))
LEFT_C, RIGHT_C = LEFT + (STRIPE - 1) / 2.0, RIGHT + (STRIPE - 1) / 2.0
SHIFT = int(HALF // 2)                                         # lane offset that stays in the image
JUMP = 2 * CFG["MAX_JUMP_PX"]                                  # a jump the tracker must reject
# a slide the tracker must follow: its memory is the median of MEMORY_FRAMES positions,
# which lags (MEMORY_FRAMES - 1) // 2 steps behind, and the lag + 1 step must stay within MAX_JUMP_PX
STEP = max(1, CFG["MAX_JUMP_PX"] // ((CFG["MEMORY_FRAMES"] - 1) // 2 + 2))
EDGES = CFG["SCAN_Y"] + _sliceEdges(CFG["SCAN_HEIGHT"], CFG["NUM_SLICES"])  # slice rows
# perspective lane: each line moves SLOPE px per row towards HORIZON_Y; DRIFT moves the
# centre too, so a band at another height sees a known error
SLOPE = HALF / (Y_EVAL - CFG["HORIZON_Y"])
DRIFT = 0.1
# a bend coefficient using 80 % of MAX_BEND_PX over the band
BEND = 0.8 * CFG["MAX_BEND_PX"] / (CFG["SCAN_HEIGHT"] / 2.0) ** 2


def _frame(*stripes, width=STRIPE):
    """Black BGR frame with full-height white vertical stripes starting at the given columns."""
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for start in stripes:
        frame[:, start:start + width] = 255
    return frame


def test_centered_lane_has_zero_error():
    lane = detectLane(_frame(LEFT, RIGHT))
    assert lane is not None
    assert lane["left"] == pytest.approx(LEFT_C, abs=0.5)
    assert lane["right"] == pytest.approx(RIGHT_C, abs=0.5)
    assert lane["error"] == pytest.approx(0.0, abs=0.5)


def test_lane_shifted_right_gives_positive_error():
    lane = detectLane(_frame(LEFT + SHIFT, RIGHT + SHIFT))
    assert lane["error"] == pytest.approx(SHIFT, abs=0.5)


def test_lane_shifted_left_gives_negative_error():
    lane = detectLane(_frame(LEFT - SHIFT, RIGHT - SHIFT))
    assert lane["error"] == pytest.approx(-SHIFT, abs=0.5)


def test_right_line_only_uses_half_width():
    lane = detectLane(_frame(RIGHT))
    assert lane["left"] is None
    assert lane["center"] == pytest.approx(RIGHT_C - HALF, abs=0.5)


def test_left_line_only_uses_half_width():
    lane = detectLane(_frame(LEFT))
    assert lane["right"] is None
    assert lane["center"] == pytest.approx(LEFT_C + HALF, abs=0.5)


def test_no_lines_returns_none():
    assert detectLane(_frame()) is None
    assert detectLane(None) is None


def test_lines_outside_scan_band_are_ignored():
    frame = _frame()
    frame[:DEFAULT_CONFIG["SCAN_Y"] - 5, 96:106] = 255  # line above the band only
    assert detectLane(frame) is None


@pytest.mark.parametrize("floor", [40, 100, 130, 200])
def test_lines_are_found_at_any_exposure(floor):
    # on the real track the lines are only a little brighter than the floor
    line = min(255, floor + CFG["LINE_CONTRAST"] + 15)
    frame = np.full((HEIGHT, WIDTH, 3), floor, dtype=np.uint8)
    for start in (LEFT, RIGHT):
        frame[:, start:start + STRIPE] = line
    lane = detectLane(frame)
    assert lane["left"] == pytest.approx(LEFT_C, abs=0.5)
    assert lane["right"] == pytest.approx(RIGHT_C, abs=0.5)


def test_wide_bright_area_is_not_a_line():
    assert detectLane(_frame(50, width=3 * CFG["MAX_LINE_WIDTH_PX"])) is None


def test_grayscale_frame_is_accepted():
    lane = detectLane(_frame(LEFT, RIGHT)[:, :, 0])
    assert lane["error"] == pytest.approx(0.0, abs=0.5)


def test_speed_ramps_between_limits():
    cfg = DEFAULT_CONFIG
    speed = cfg["SPEED_MIN"]
    for _ in range(100):
        speed = nextSpeed(speed, 0, cfg)
    assert speed == cfg["BASE_SPEED"]
    for _ in range(100):
        speed = nextSpeed(speed, cfg["ERROR_SLOW_THRESHOLD_PX"] + 1, cfg)
    assert speed == cfg["SPEED_MIN"]


def test_pid_output_is_clamped():
    pid = PID(10.0, 0.0, 0.0, -250, 250)
    assert pid(1000, 0.05) == 250
    assert pid(-1000, 0.05) == -250


def test_pid_proportional_and_derivative():
    pid = PID(2.0, 0.0, 0.1, -250, 250)
    assert pid(10, 0.1) == pytest.approx(20.0)            # no derivative on first call
    assert pid(20, 0.1) == pytest.approx(40.0 + 10.0)     # kd * (20 - 10) / 0.1


def test_pid_reset_clears_integral():
    pid = PID(0.0, 1.0, 0.0, -250, 250)
    pid(10, 1.0)
    assert pid(0, 1.0) == pytest.approx(10.0)
    pid.reset()
    assert pid(0, 1.0) == pytest.approx(0.0)


def test_lane_keeping_enabled_only_in_auto():
    for mode in SystemMode:
        enabled = mode.value["lane_keeping"]["thread"]["enabled"]
        assert isinstance(enabled, bool)
        assert enabled == (mode is SystemMode.AUTO)


# ---------------------------------- live tuning / debug overlay ----------------------------------
def test_every_config_key_has_a_range():
    assert set(CONFIG_RANGES) == set(DEFAULT_CONFIG)
    for key, (low, high, _) in CONFIG_RANGES.items():
        assert low <= DEFAULT_CONFIG[key] <= high, key


def test_sanitize_config_casts_clamps_and_drops_unknown_keys():
    defaults = dict(DEFAULT_CONFIG)
    cfg = sanitizeConfig({"SCAN_Y": "200.4", "KP": "2", "LINE_CONTRAST": 9999, "BOGUS": 1, "KD": "x"})
    assert cfg["SCAN_Y"] == 200 and isinstance(cfg["SCAN_Y"], int)
    assert cfg["KP"] == 2.0 and isinstance(cfg["KP"], float)
    assert cfg["LINE_CONTRAST"] == CONFIG_RANGES["LINE_CONTRAST"][1]
    assert cfg["KD"] == DEFAULT_CONFIG["KD"]  # invalid value ignored
    assert "BOGUS" not in cfg
    assert DEFAULT_CONFIG == defaults  # defaults are not mutated


def test_sanitize_config_keeps_kernel_odd_and_sign_unit():
    cfg = sanitizeConfig({"MAX_LINE_WIDTH_PX": 30, "STEER_SIGN": -0.3})
    assert cfg["MAX_LINE_WIDTH_PX"] % 2 == 1
    assert cfg["STEER_SIGN"] == -1


def test_sanitize_config_keeps_speed_min_below_base_speed():
    cfg = sanitizeConfig({"SPEED_MIN": 500, "BASE_SPEED": 0})
    assert cfg["SPEED_MIN"] <= cfg["BASE_SPEED"] == 0
    assert nextSpeed(300, 0.0, cfg) == 0
    assert nextSpeed(300, 999.0, cfg) == 0


def test_sanitize_config_merges_onto_base():
    base = sanitizeConfig({"KP": 3.0})
    cfg = sanitizeConfig({"KI": 0.5}, base)
    assert cfg["KP"] == 3.0 and cfg["KI"] == 0.5


def test_debug_detection_returns_band_and_mask():
    lane = detectLane(_frame(LEFT, RIGHT), debug=True)
    assert lane["error"] == pytest.approx(0.0, abs=0.5)
    assert lane["y0"] == DEFAULT_CONFIG["SCAN_Y"]
    assert lane["y1"] == DEFAULT_CONFIG["SCAN_Y"] + DEFAULT_CONFIG["SCAN_HEIGHT"]
    assert lane["mask"].shape == (DEFAULT_CONFIG["SCAN_HEIGHT"], WIDTH)
    assert lane["mask"][:, int(LEFT_C)].all()


def test_debug_detection_without_lines_still_returns_band():
    lane = detectLane(_frame(), debug=True)
    assert lane["center"] is None and lane["error"] is None
    assert lane["left"] is None and lane["right"] is None
    assert "mask" in lane


def test_overlay_draws_inside_the_band():
    frame = _frame(LEFT, RIGHT)
    lane = detectLane(frame, debug=True)
    drawn = drawLaneOverlay(frame.copy(), lane)
    assert drawn.shape == frame.shape
    assert not np.array_equal(drawn[lane["y0"]:lane["y1"]], frame[lane["y0"]:lane["y1"]])
    # no lane: the band is still drawn
    empty = _frame()
    assert not np.array_equal(drawLaneOverlay(empty.copy(), detectLane(empty, debug=True)), empty)


class _FakeSubscriber:
    def __init__(self, value):
        self.value = value

    def receive(self):
        value, self.value = self.value, None
        return value


def test_thread_applies_live_config_to_cfg_and_pid():
    # plain queues: nothing has to be pickled to another process
    queues = {name: queue.Queue() for name in ("Critical", "Warning", "General", "Config")}
    thread = threadLaneKeeping(queues)
    try:
        thread.configSubscriber = _FakeSubscriber(dict(DEFAULT_CONFIG, KP=2.5, KD=0.2, STEER_LIMIT=100))
        thread.thread_work()
        assert thread.cfg["KP"] == 2.5
        assert thread.pid.kp == 2.5 and thread.pid.kd == 0.2
        assert (thread.pid.outMin, thread.pid.outMax) == (-100, 100)
    finally:
        thread.frameReader.close()


# ---------------------------------- lane regularity ----------------------------------


def _road(floor=90):
    return np.full((HEIGHT, WIDTH, 3), floor, dtype=np.uint8)


def _drawCurve(frame, xAtEval, slope, bend=0.0, value=160, thickness=7):
    """Line x = xAtEval + slope*t + bend*t^2 with t = y - Y_EVAL, over the lower image."""
    ys = np.arange(CFG["HORIZON_Y"], HEIGHT, dtype=float)
    t = ys - Y_EVAL
    xs = xAtEval + slope * t + bend * t * t
    points = np.stack([xs, ys], axis=1).round().astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [points], False, (value, value, value), thickness)
    return frame


def _perspectiveLane(centre=CENTRE, bend=0.0):
    """Two lines converging upwards like the real track (see ../Frames): the expected
    lane width apart at Y_EVAL and meeting at HORIZON_Y."""
    frame = _road()
    _drawCurve(frame, centre - HALF, -SLOPE + DRIFT, bend)
    _drawCurve(frame, centre + HALF, SLOPE + DRIFT, bend)
    return frame


def _bandPositions(count=4):
    """SCAN_Y values from just below the horizon to the bottom of the image."""
    low = CFG["HORIZON_Y"] + CFG["SCAN_HEIGHT"] // 2
    high = HEIGHT - CFG["SCAN_HEIGHT"]
    return [int(round(y)) for y in np.linspace(low, high, count)]


def test_perspective_lane_is_found():
    lane = detectLane(_perspectiveLane())
    assert lane["left"] == pytest.approx(CENTRE - HALF, abs=1.5)
    assert lane["right"] == pytest.approx(CENTRE + HALF, abs=1.5)
    assert lane["error"] == pytest.approx(0.0, abs=1.5)


def test_turning_lane_needs_curved_fit():
    frame = _perspectiveLane(bend=BEND)  # 80 % of MAX_BEND_PX over the band
    lane = detectLane(frame)
    assert lane is not None and lane["left"] is not None and lane["right"] is not None
    assert lane["error"] == pytest.approx(0.0, abs=2.0)
    assert lane["state"] == "BOTH"
    # a straight fit leaves only short, low-confidence pieces of the curve
    assert detectLane(frame, dict(DEFAULT_CONFIG, FIT_DEGREE=1)) is None


def test_too_sharp_bend_is_not_a_lane_line():
    frame = _perspectiveLane(bend=BEND)
    assert detectLane(frame, dict(DEFAULT_CONFIG, MAX_BEND_PX=0.4 * CFG["MAX_BEND_PX"])) is None


MID = int(CENTRE)  # a column in the middle of the lane


def _paper(frame):
    frame[EDGES[3]:EDGES[4], MID - 19:MID + 1] = 255   # small sheet: crosses one slice only
    return frame


def _box(frame):
    frame[EDGES[0] + 4:EDGES[-1], MID - 15:MID + 7] = 230  # upright box edge over the whole band, mid-lane
    return frame


def _thirdLine(frame):
    return _drawCurve(frame, CENTRE + 2 * HALF, SLOPE + DRIFT)  # parallel line half a lane right of the lane


def _diagonalEdge(frame):
    x0, y0 = int(round(CENTRE + 0.45 * HALF)), int(EDGES[0]) + 6
    x1, y1 = x0 + int(round(0.3 * HALF)), y0 + int(EDGES[2] - EDGES[0]) - 1
    cv2.line(frame, (x0, y0), (x1, y1), (255, 255, 255), 3)  # short slanted edge
    return frame


@pytest.mark.parametrize("artifact", [_paper, _box, _thirdLine, _diagonalEdge])
def test_artifacts_do_not_move_the_lane(artifact):
    clean = detectLane(_perspectiveLane())
    dirty = detectLane(artifact(_perspectiveLane()))
    assert dirty is not None
    assert dirty["left"] == pytest.approx(clean["left"], abs=1.0)
    assert dirty["right"] == pytest.approx(clean["right"], abs=1.0)


def test_debug_result_lists_candidates_and_fits():
    lane = detectLane(_box(_perspectiveLane()), debug=True)
    assert lane["y_eval"] == pytest.approx(Y_EVAL)
    assert len(lane["slices"]) == DEFAULT_CONFIG["NUM_SLICES"] + 1
    sides = {side for _, _, side in lane["candidates"]}
    assert sides == {"left", "right", None}       # the box strokes are unused
    assert lane["lines"]["left"] is not None and lane["lines"]["right"] is not None
    assert len(lane["rejected"]) == 1             # the box is line-shaped but not part of the lane
    drawLaneOverlay(_perspectiveLane(), lane)     # draws without errors


def test_tracker_rejects_a_sudden_jump_then_relocks():
    tracker = LaneTracker()
    for _ in range(5):
        assert tracker.update(_frame(RIGHT))["right"] == pytest.approx(RIGHT_C, abs=0.5)
    jumped = _frame(RIGHT + JUMP)                  # JUMP > MAX_JUMP_PX
    assert detectLane(jumped) is not None          # stateless detection would take it
    for _ in range(DEFAULT_CONFIG["MEMORY_FRAMES"]):
        assert tracker.update(jumped) is None
    lane = tracker.update(jumped)                  # memory dropped: relocked
    assert lane["right"] == pytest.approx(RIGHT_C + JUMP, abs=0.5)
    assert set(lane) == set(RESULT_KEYS)


def test_tracker_without_memory_is_stateless():
    tracker = LaneTracker(dict(DEFAULT_CONFIG, MEMORY_FRAMES=0))
    tracker.update(_frame(RIGHT))
    assert tracker.update(_frame(RIGHT + JUMP))["right"] == pytest.approx(RIGHT_C + JUMP, abs=0.5)


def test_tracker_forgets_after_missed_frames():
    for misses, forgotten in ((DEFAULT_CONFIG["MAX_MISSED_FRAMES"] - 1, False),
                              (DEFAULT_CONFIG["MAX_MISSED_FRAMES"], True)):
        tracker = LaneTracker()
        for _ in range(5):
            tracker.update(_frame(RIGHT))
        for _ in range(misses):
            assert tracker.update(_frame()) is None
        assert (tracker.update(_frame(RIGHT + JUMP)) is not None) == forgotten


def test_tracker_set_config_resets_memory():
    tracker = LaneTracker()
    for _ in range(5):
        tracker.update(_frame(RIGHT))
    tracker.setConfig(dict(DEFAULT_CONFIG, KP=2.0))
    assert tracker.update(_frame(RIGHT + JUMP)) is not None


# ---------------------------------- best left/right, lane state, recovery ----------------------------------
def test_lane_state_reports_which_lines_are_seen():
    both = detectLane(_frame(LEFT, RIGHT))
    assert both["state"] == "BOTH" and both["outside"] is None
    assert both["leftConfidence"] > 0.9 and both["rightConfidence"] > 0.9
    left = detectLane(_frame(LEFT))
    assert left["state"] == "LEFT_ONLY" and left["rightConfidence"] is None
    right = detectLane(_frame(RIGHT))
    assert right["state"] == "RIGHT_ONLY" and right["outside"] is None  # on its own side: inside
    assert detectLane(_frame()) is None
    assert detectLane(_frame(), debug=True)["state"] == "NONE"


def test_lane_width_follows_the_perspective():
    # higher up the lane is narrower (~ (y - HORIZON_Y) / (LANE_WIDTH_REF_Y - HORIZON_Y)),
    # so moving the band must not break the pair
    for scanY in _bandPositions():
        lane = detectLane(_perspectiveLane(), dict(DEFAULT_CONFIG, SCAN_Y=scanY))
        assert lane["state"] == "BOTH", scanY
        # DRIFT moves the fixture's true centre by DRIFT px per row
        yEval = scanY + (DEFAULT_CONFIG["SCAN_HEIGHT"] - 1) / 2.0
        assert lane["error"] == pytest.approx(DRIFT * (yEval - Y_EVAL), abs=1.5), scanY


def test_single_line_centre_uses_the_perspective_half_width():
    cfg = dict(DEFAULT_CONFIG, SCAN_Y=_bandPositions()[0])
    full = detectLane(_perspectiveLane(), cfg)
    single = _road()
    _drawCurve(single, CENTRE - HALF, -SLOPE + DRIFT)  # left line only
    lane = detectLane(single, cfg)
    assert lane["state"] == "LEFT_ONLY"
    assert lane["center"] == pytest.approx(full["center"], abs=2.0)


def test_low_confidence_lines_are_ignored():
    # a stroke in the k top slices: coverage k / NUM_SLICES, just below MIN_LINE_CONFIDENCE
    k = math.ceil(CFG["NUM_SLICES"] * CFG["MIN_LINE_CONFIDENCE"]) - 1
    frame = _road()
    frame[EDGES[0]:EDGES[k], LEFT:LEFT + STRIPE] = 160
    assert detectLane(frame) is None
    lane = detectLane(frame, dict(DEFAULT_CONFIG, MIN_LINE_CONFIDENCE=k / CFG["NUM_SLICES"] - 0.05))
    assert lane["state"] == "LEFT_ONLY"


def test_tracker_knows_when_the_car_is_outside_the_lane():
    tracker = LaneTracker()
    for _ in range(5):
        assert tracker.update(_frame(LEFT, RIGHT))["state"] == "BOTH"
    # the car drifts right over the right line: only that line is seen, sliding left
    for start in range(RIGHT, LEFT, -STEP):
        lane = tracker.update(_frame(start))
        assert lane["state"] == "RIGHT_ONLY", start
    assert lane["outside"] == "right"
    assert lane["error"] < -1.5 * HALF   # steer left, back across the line


def _lockOntoWrongSide(tracker):
    """Make the tracker remember the left line as the right one: a single line
    right of the image centre (so: the right line) that slides to the left line's place."""
    start = int(round(CENTRE + STEP - (STRIPE - 1) / 2.0))
    for x in list(range(start, LEFT, -STEP)) + [LEFT]:
        tracker.update(_frame(x))


def test_tracker_relocks_when_a_lane_pair_contradicts_the_memory():
    tracker = LaneTracker()
    _lockOntoWrongSide(tracker)
    # the real right line appears: it is a full lane width from the remembered "right"
    lane = tracker.update(_frame(LEFT, RIGHT))
    assert lane["state"] == "RIGHT_ONLY" and lane["outside"] == "right"
    for _ in range(DEFAULT_CONFIG["MEMORY_FRAMES"] - 1):
        tracker.update(_frame(LEFT, RIGHT))
    lane = tracker.update(_frame(LEFT, RIGHT))     # memory dropped: relocked onto the pair
    assert lane["state"] == "BOTH"
    assert lane["left"] == pytest.approx(LEFT_C, abs=0.5)
    assert lane["right"] == pytest.approx(RIGHT_C, abs=0.5)
    assert lane["error"] == pytest.approx(0.0, abs=0.5)


def test_tracker_keeps_its_lane_next_to_a_rejected_pair():
    # the car's lane is LEFT..RIGHT; the left line vanishes and a line of the next
    # lane shows up right of it (NEXT px: within LANE_WIDTH_TOL_PX of a lane width).
    # That pair does not contain the image centre, so it must not cause a relock.
    tracker = LaneTracker()
    for _ in range(5):
        tracker.update(_frame(LEFT, RIGHT))
    NEXT = int(round(2 * HALF - 0.8 * CFG["LANE_WIDTH_TOL_PX"]))
    for _ in range(3 * DEFAULT_CONFIG["MEMORY_FRAMES"]):
        lane = tracker.update(_frame(RIGHT, RIGHT + NEXT))
        assert lane["state"] == "RIGHT_ONLY"
        assert lane["right"] == pytest.approx(RIGHT_C, abs=0.5)


class _FakeFrameReader:
    def read(self, notification):
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), 1.0, notification

    def close(self):
        pass


class _RecordingSender:
    def __init__(self):
        self.sent = []

    def send(self, value):
        self.sent.append(value)


def test_thread_recovers_at_low_speed_with_one_line():
    queues = {name: queue.Queue() for name in ("Critical", "Warning", "General", "Config")}
    thread = threadLaneKeeping(queues)
    thread.frameReader = _FakeFrameReader()
    thread.cameraSubscriber = type("Sub", (), {"receive": lambda self: {"seq": 1}})()
    thread.speedSender, thread.steerSender = _RecordingSender(), _RecordingSender()
    thread.laneStateSender, thread.laneKeepingSender = _RecordingSender(), _RecordingSender()
    thread.active = True
    thread.speed = DEFAULT_CONFIG["BASE_SPEED"]
    thread.tracker.update = lambda frame: {
        "center": 50.0, "left": None, "right": 150.0, "error": -205.5, "state": "RIGHT_ONLY",
        "outside": "right", "leftConfidence": None, "rightConfidence": 0.9,
    }
    for _ in range(3):
        thread.thread_work()
    assert all(int(v) <= DEFAULT_CONFIG["RECOVERY_SPEED"] for v in thread.speedSender.sent)
    assert int(thread.steerSender.sent[-1]) < 0
    assert thread.laneStateSender.sent == ["RIGHT_ONLY_OUTSIDE"]


def _activeThread(notification=None):
    """Active lane keeping thread with fake I/O; the camera announces `notification`."""
    queues = {name: queue.Queue() for name in ("Critical", "Warning", "General", "Config")}
    thread = threadLaneKeeping(queues)
    thread.frameReader = _FakeFrameReader()
    thread.cameraSubscriber = type("Sub", (), {"receive": lambda self: notification})()
    thread.speedSender, thread.steerSender = _RecordingSender(), _RecordingSender()
    thread.laneStateSender, thread.laneKeepingSender = _RecordingSender(), _RecordingSender()
    thread.active = True
    return thread


def test_thread_stops_when_the_frame_stream_goes_stale():
    now = [100.0]
    thread = _activeThread({"seq": 1})
    thread.clock = lambda: now[0]
    thread._resetControl()
    thread.tracker.update = lambda frame: {
        "center": 305.5, "left": 205.5, "right": 405.5, "error": 50.0, "state": "BOTH",
        "outside": None, "leftConfidence": 0.9, "rightConfidence": 0.9,
    }
    thread.thread_work()
    assert int(thread.speedSender.sent[-1]) > 0
    assert int(thread.steerSender.sent[-1]) != 0

    # the camera stops announcing frames
    thread.cameraSubscriber = type("Sub", (), {"receive": lambda self: None})()
    now[0] += threadLaneKeepingModule.FRAME_TIMEOUT_S / 2
    thread.thread_work()
    assert int(thread.speedSender.sent[-1]) > 0  # still within the timeout
    now[0] += threadLaneKeepingModule.FRAME_TIMEOUT_S
    thread.thread_work()
    thread.thread_work()
    assert thread.speedSender.sent[-1] == "0"
    assert thread.speedSender.sent.count("0") == 1  # sent once, not every iteration
    assert thread.steerSender.sent[-1] == "0"  # wheels centred, not left in the turn
    assert thread.steerSender.sent.count("0") == 1
    assert thread.laneStateSender.sent[-1] == "NONE"


def test_thread_stops_when_frames_cannot_be_read():
    now = [100.0]
    thread = _activeThread({"seq": 1})
    thread.clock = lambda: now[0]
    thread._resetControl()
    thread.frameReader = type("Reader", (), {"read": lambda self, n: None, "close": lambda self: None})()
    now[0] += 2 * threadLaneKeepingModule.FRAME_TIMEOUT_S
    thread.thread_work()
    assert thread.speedSender.sent == ["0"]
    assert thread.steerSender.sent == ["0"]


def test_thread_stops_when_max_missed_frames_is_lowered_live():
    thread = _activeThread({"seq": 1})
    thread.tracker.update = lambda frame: None
    for _ in range(5):
        thread.thread_work()
    assert thread.speedSender.sent == []
    thread.cfg["MAX_MISSED_FRAMES"] = 3  # already 5 missed: >= still stops
    thread.thread_work()
    assert thread.speedSender.sent == ["0"]
    assert thread.steerSender.sent == ["0"]
