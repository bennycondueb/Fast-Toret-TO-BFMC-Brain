"""Lane detection and steering control for lane keeping.

Pure functions (no messaging) so they can be unit-tested. The approach follows
donkeycar's LineFollower (autorope/donkeycar, MIT): threshold the local contrast
in a horizontal band of the image, take a column histogram and drive the peak position with a PID.
Here it is extended to two lines: the lane centre is the midpoint between the
left and right line, and it is steered to the image centre.
"""
from src.utils.math_utils import _clamp

import cv2
import numpy as np

DEFAULT_CONFIG = {
    # detection band on the 512x270 lores (serialCamera) frame
    "SCAN_Y": 180,                 # first row of the band (band must end above the car's bumper, row ~225)
    "SCAN_HEIGHT": 40,             # band height in rows
    "LINE_CONTRAST": 20,           # min gray levels a marking must be brighter than the floor beside it
    "MAX_LINE_WIDTH_PX": 41,       # bright areas wider than this are not lines (odd)
    "MIN_LINE_PIXELS": 6,          # min mask pixels in a column to accept a line
    "LANE_HALF_WIDTH_PX": 100,     # half lane width in the band, used when only one line is visible
    # steering PID: error in pixels -> steer in deci-degrees
    "KP": 1.5,
    "KI": 0.0,
    "KD": 0.05,
    "STEER_LIMIT": 250,            # deci-degrees (+-25 deg)
    "STEER_SIGN": 1,               # flip to -1 if the car steers away from the centre
    # speed ramp in mm/s (donkeycar-style throttle stepping)
    "BASE_SPEED": 150,
    "SPEED_MIN": 100,
    "SPEED_STEP": 10,
    "ERROR_SLOW_THRESHOLD_PX": 40,
    # safety
    "MAX_MISSED_FRAMES": 10,       # frames without a lane before stopping
}

# (min, max, step) for every DEFAULT_CONFIG key: bounds for live tuning from the dashboard
CONFIG_RANGES = {
    "SCAN_Y": (0, 269, 1),
    "SCAN_HEIGHT": (1, 120, 1),
    "LINE_CONTRAST": (1, 255, 1),
    "MAX_LINE_WIDTH_PX": (3, 101, 2),
    "MIN_LINE_PIXELS": (1, 120, 1),
    "LANE_HALF_WIDTH_PX": (20, 256, 1),
    "KP": (0.0, 5.0, 0.05),
    "KI": (0.0, 1.0, 0.01),
    "KD": (0.0, 1.0, 0.01),
    "STEER_LIMIT": (0, 250, 5),
    "STEER_SIGN": (-1, 1, 2),
    "BASE_SPEED": (0, 500, 10),
    "SPEED_MIN": (0, 500, 10),
    "SPEED_STEP": (0, 100, 1),
    "ERROR_SLOW_THRESHOLD_PX": (0, 256, 1),
    "MAX_MISSED_FRAMES": (1, 100, 1),
}


def sanitizeConfig(updates, base=DEFAULT_CONFIG):
    """Merge updates into a copy of base, keeping only known keys.

    Each value is cast to the type of its default and clamped to CONFIG_RANGES,
    so arbitrary input (e.g. from the dashboard) cannot break detection.
    Invalid values are ignored.
    """
    cfg = dict(base)
    if not isinstance(updates, dict):
        return cfg
    for key, value in updates.items():
        if key not in DEFAULT_CONFIG:
            continue
        cast = type(DEFAULT_CONFIG[key])
        try:
            value = float(value)
            if value != value:  # NaN
                continue
            if key == "STEER_SIGN":
                cfg[key] = 1 if value >= 0 else -1
                continue
            value = cast(round(value)) if cast is int else cast(value)
        except (TypeError, ValueError, OverflowError):
            continue
        low, high, _ = CONFIG_RANGES[key]
        value = _clamp(value, low, high)
        if key == "MAX_LINE_WIDTH_PX" and value % 2 == 0:
            value += 1  # the top-hat kernel must be odd
        cfg[key] = value
    return cfg



def _linePosition(hist, start, stop, minPixels):
    """Centre column of the strongest line in hist[start:stop], or None.

    The line is the contiguous run of columns around the peak whose count is at
    least half the peak; its midpoint is returned so wide lines are centred.
    """
    segment = hist[start:stop]
    if segment.size == 0:
        return None
    peak = int(np.argmax(segment))
    peakValue = int(segment[peak])
    if peakValue < minPixels:
        return None
    half = peakValue / 2.0
    left = peak
    while left > 0 and segment[left - 1] >= half:
        left -= 1
    right = peak
    while right < segment.size - 1 and segment[right + 1] >= half:
        right += 1
    return start + (left + right) / 2.0


def _bandMask(frame, cfg):
    """Binary mask of the line candidates in the detection band.

    Returns (y0, y1, mask) where mask covers frame rows y0:y1.
    """
    height = frame.shape[0]
    y0 = _clamp(int(cfg["SCAN_Y"]), 0, height - 1)
    y1 = _clamp(y0 + int(cfg["SCAN_HEIGHT"]), y0 + 1, height)
    band = frame[y0:y1]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # The top-hat keeps only bright stripes narrower than the kernel, measured
    # against the floor next to them, so the result does not depend on exposure.
    kernel = np.ones((1, int(cfg["MAX_LINE_WIDTH_PX"])), np.uint8)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = cv2.inRange(contrast, int(cfg["LINE_CONTRAST"]), 255)
    return y0, y1, mask


def detectLane(frame, cfg=DEFAULT_CONFIG, debug=False):
    """Find the lane centre in a BGR (or grayscale) frame.

    Returns {"center", "left", "right", "error"} where error is the lane centre
    minus the image centre in pixels (positive: lane is to the right), or None
    when no line is visible. left/right are None for a line that was not found.

    With debug=True the result also holds "y0", "y1" (band rows) and "mask"
    (the band's line mask), and a dict with center/error None is returned
    instead of None when no line is visible, so the band can still be drawn.
    """
    if frame is None:
        return None
    width = frame.shape[1]
    y0, y1, mask = _bandMask(frame, cfg)
    hist = np.count_nonzero(mask, axis=0)

    mid = width // 2
    minPixels = int(cfg["MIN_LINE_PIXELS"])
    left = _linePosition(hist, 0, mid, minPixels)
    right = _linePosition(hist, mid, width, minPixels)

    if left is not None and right is not None:
        center = (left + right) / 2.0
    elif right is not None:
        center = right - cfg["LANE_HALF_WIDTH_PX"]
    elif left is not None:
        center = left + cfg["LANE_HALF_WIDTH_PX"]
    else:
        center = None

    if center is None and not debug:
        return None
    result = {
        "center": center,
        "left": left,
        "right": right,
        "error": None if center is None else center - (width - 1) / 2.0,
    }
    if debug:
        result.update({"y0": y0, "y1": y1, "mask": mask})
    return result


def drawLaneOverlay(frame, lane):
    """Draw a detectLane(..., debug=True) result onto a BGR frame in place.

    Yellow: detection band. Green tint: mask pixels. Blue/red: left/right line.
    Green marker: lane centre. White marker: image centre.
    """
    if frame is None or lane is None or frame.ndim != 3:
        return frame
    width = frame.shape[1]
    y0, y1, mask = lane["y0"], lane["y1"], lane["mask"]

    band = frame[y0:y1]
    hit = mask > 0
    band[hit] = (0.4 * band[hit] + 0.6 * np.array((0, 255, 0))).astype(np.uint8)
    cv2.rectangle(frame, (0, y0), (width - 1, y1 - 1), (0, 255, 255), 1)

    for key, color in (("left", (255, 0, 0)), ("right", (0, 0, 255))):
        if lane[key] is not None:
            x = int(round(lane[key]))
            cv2.line(frame, (x, y0), (x, y1 - 1), color, 2)

    imageCentre = int(round((width - 1) / 2.0))
    cv2.line(frame, (imageCentre, y1), (imageCentre, y1 + 10), (255, 255, 255), 2)
    if lane["center"] is not None:
        cx = int(round(_clamp(lane["center"], 0, width - 1)))
        cv2.drawMarker(frame, (cx, y1 + 5), (0, 255, 0), cv2.MARKER_TRIANGLE_UP, 12, 2)
        label = f"err {lane['error']:+.0f}px"
    else:
        label = "no lane"
    cv2.putText(frame, label, (5, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1, cv2.LINE_AA)
    return frame


def nextSpeed(current, error, cfg=DEFAULT_CONFIG):
    """Slow down while far from the lane centre, speed up when close to it."""
    if abs(error) > cfg["ERROR_SLOW_THRESHOLD_PX"]:
        current -= cfg["SPEED_STEP"]
    else:
        current += cfg["SPEED_STEP"]
    return _clamp(current, cfg["SPEED_MIN"], cfg["BASE_SPEED"])


class PID:
    """Minimal PID controller with output and anti-windup clamping."""

    def __init__(self, kp, ki, kd, outMin, outMax):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.outMin = outMin
        self.outMax = outMax
        self.reset()

    def reset(self):
        self._integral = 0.0
        self._prevError = None

    def __call__(self, error, dt):
        dt = max(float(dt), 1e-3)
        if self.ki:
            self._integral += error * dt
            # keep the integral term alone within the output range
            self._integral = _clamp(self._integral, self.outMin / abs(self.ki), self.outMax / abs(self.ki))
        derivative = 0.0 if self._prevError is None else (error - self._prevError) / dt
        self._prevError = error
        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        return _clamp(output, self.outMin, self.outMax)
