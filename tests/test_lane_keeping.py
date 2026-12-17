"""Unit tests for lane detection, speed ramp and PID used by lane keeping."""

import numpy as np
import pytest

from multiprocessing import Queue

from src.algorithms.laneKeeping.laneDetector import (
    CONFIG_RANGES,
    DEFAULT_CONFIG,
    PID,
    detectLane,
    drawLaneOverlay,
    nextSpeed,
    sanitizeConfig,
)
from src.algorithms.laneKeeping.threads.threadLaneKeeping import threadLaneKeeping
from src.statemachine.systemMode import SystemMode

HEIGHT, WIDTH = 270, 512


def _frame(*stripes, width=10):
    """Black BGR frame with full-height white vertical stripes starting at the given columns."""
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for start in stripes:
        frame[:, start:start + width] = 255
    return frame


def test_centered_lane_has_zero_error():
    # stripe centres 100.5 and 410.5 are symmetric around the image centre 255.5
    lane = detectLane(_frame(96, 406))
    assert lane is not None
    assert lane["left"] == pytest.approx(100.5, abs=0.5)
    assert lane["right"] == pytest.approx(410.5, abs=0.5)
    assert lane["error"] == pytest.approx(0.0, abs=0.5)


def test_lane_shifted_right_gives_positive_error():
    lane = detectLane(_frame(146, 456))
    assert lane["error"] == pytest.approx(50.0, abs=0.5)


def test_lane_shifted_left_gives_negative_error():
    lane = detectLane(_frame(46, 356))
    assert lane["error"] == pytest.approx(-50.0, abs=0.5)


def test_right_line_only_uses_half_width():
    lane = detectLane(_frame(406))
    assert lane["left"] is None
    assert lane["center"] == pytest.approx(410.5 - DEFAULT_CONFIG["LANE_HALF_WIDTH_PX"], abs=0.5)


def test_left_line_only_uses_half_width():
    lane = detectLane(_frame(96))
    assert lane["right"] is None
    assert lane["center"] == pytest.approx(100.5 + DEFAULT_CONFIG["LANE_HALF_WIDTH_PX"], abs=0.5)


def test_no_lines_returns_none():
    assert detectLane(_frame()) is None
    assert detectLane(None) is None


def test_lines_outside_scan_band_are_ignored():
    frame = _frame()
    frame[:DEFAULT_CONFIG["SCAN_Y"] - 5, 96:106] = 255  # line above the band only
    assert detectLane(frame) is None


@pytest.mark.parametrize("floor, line", [(40, 70), (100, 160), (130, 170), (200, 240)])
def test_lines_are_found_at_any_exposure(floor, line):
    # on the real track the lines are only ~40 gray levels brighter than the floor
    frame = np.full((HEIGHT, WIDTH, 3), floor, dtype=np.uint8)
    for start in (96, 406):
        frame[:, start:start + 10] = line
    lane = detectLane(frame)
    assert lane["left"] == pytest.approx(100.5, abs=0.5)
    assert lane["right"] == pytest.approx(410.5, abs=0.5)


def test_wide_bright_area_is_not_a_line():
    assert detectLane(_frame(50, width=120)) is None


def test_grayscale_frame_is_accepted():
    lane = detectLane(_frame(96, 406)[:, :, 0])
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
    cfg = sanitizeConfig({"SCAN_Y": "200.4", "KP": "2", "LINE_CONTRAST": 9999, "BOGUS": 1, "KD": "x"})
    assert cfg["SCAN_Y"] == 200 and isinstance(cfg["SCAN_Y"], int)
    assert cfg["KP"] == 2.0 and isinstance(cfg["KP"], float)
    assert cfg["LINE_CONTRAST"] == CONFIG_RANGES["LINE_CONTRAST"][1]
    assert cfg["KD"] == DEFAULT_CONFIG["KD"]  # invalid value ignored
    assert "BOGUS" not in cfg
    assert DEFAULT_CONFIG["SCAN_Y"] == 180  # defaults are not mutated


def test_sanitize_config_keeps_kernel_odd_and_sign_unit():
    cfg = sanitizeConfig({"MAX_LINE_WIDTH_PX": 30, "STEER_SIGN": -0.3})
    assert cfg["MAX_LINE_WIDTH_PX"] % 2 == 1
    assert cfg["STEER_SIGN"] == -1


def test_sanitize_config_merges_onto_base():
    base = sanitizeConfig({"KP": 3.0})
    cfg = sanitizeConfig({"KI": 0.5}, base)
    assert cfg["KP"] == 3.0 and cfg["KI"] == 0.5


def test_debug_detection_returns_band_and_mask():
    lane = detectLane(_frame(96, 406), debug=True)
    assert lane["error"] == pytest.approx(0.0, abs=0.5)
    assert lane["y0"] == DEFAULT_CONFIG["SCAN_Y"]
    assert lane["y1"] == DEFAULT_CONFIG["SCAN_Y"] + DEFAULT_CONFIG["SCAN_HEIGHT"]
    assert lane["mask"].shape == (DEFAULT_CONFIG["SCAN_HEIGHT"], WIDTH)
    assert lane["mask"][:, 100].all()


def test_debug_detection_without_lines_still_returns_band():
    lane = detectLane(_frame(), debug=True)
    assert lane["center"] is None and lane["error"] is None
    assert lane["left"] is None and lane["right"] is None
    assert "mask" in lane


def test_overlay_draws_inside_the_band():
    frame = _frame(96, 406)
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
    queues = {name: Queue() for name in ("Critical", "Warning", "General", "Config")}
    thread = threadLaneKeeping(queues)
    try:
        thread.configSubscriber = _FakeSubscriber(dict(DEFAULT_CONFIG, KP=2.5, KD=0.2, STEER_LIMIT=100))
        thread.thread_work()
        assert thread.cfg["KP"] == 2.5
        assert thread.pid.kp == 2.5 and thread.pid.kd == 0.2
        assert (thread.pid.outMin, thread.pid.outMax) == (-100, 100)
    finally:
        thread.frameReader.close()
