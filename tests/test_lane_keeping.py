"""Unit tests for lane detection, speed ramp and PID used by lane keeping."""

import numpy as np
import pytest

from src.algorithms.laneKeeping.laneDetector import DEFAULT_CONFIG, PID, detectLane, nextSpeed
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
