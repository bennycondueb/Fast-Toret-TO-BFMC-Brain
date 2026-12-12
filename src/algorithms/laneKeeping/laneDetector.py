"""Lane detection and steering control for lane keeping.

Pure functions (no messaging) so they can be unit-tested. The approach follows
donkeycar's LineFollower (autorope/donkeycar, MIT): threshold the local contrast
in a horizontal band of the image, take a column histogram and drive the peak position with a PID.
Here it is extended to two lines: the lane centre is the midpoint between the
left and right line, and it is steered to the image centre.
"""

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


def _clamp(value, lower, upper):
    return max(lower, min(upper, value))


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


def detectLane(frame, cfg=DEFAULT_CONFIG):
    """Find the lane centre in a BGR (or grayscale) frame.

    Returns {"center", "left", "right", "error"} where error is the lane centre
    minus the image centre in pixels (positive: lane is to the right), or None
    when no line is visible. left/right are None for a line that was not found.
    """
    if frame is None:
        return None
    height, width = frame.shape[:2]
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
        return None

    return {
        "center": center,
        "left": left,
        "right": right,
        "error": center - (width - 1) / 2.0,
    }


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
