"""Lane detection and steering control for lane keeping.

Pure functions (no messaging) so they can be unit-tested. The approach starts
from donkeycar's LineFollower (autorope/donkeycar, MIT): threshold the local
contrast in a horizontal band of the image and drive the line position with a PID.
Here it is extended to two lines: the lane centre is the midpoint between the
left and right line, and it is steered to the image centre.

Lane regularity: the band is cut into horizontal slices, line-like strokes are
found in each slice and chained bottom-up; only chains that fit a straight or
gently curved line (x = poly(y)) with enough confidence are lane lines. The best
left and right lines must be about a lane width apart (the width follows the
perspective, see _expectedHalfWidth), and LaneTracker keeps each line near its
recent position. With a single line the car is likely outside the lane: the
result's "state" and "outside" say so.
"""
from collections import deque

from src.utils.math_utils import _clamp

import cv2
import numpy as np

DEFAULT_CONFIG = {
    # detection band on the 512x270 lores (serialCamera) frame
    "SCAN_Y": 190,                 # first row of the band (band must end above the car's bumper, row ~225)
    "SCAN_HEIGHT": 65,             # band height in rows
    "LINE_CONTRAST": 25,           # min gray levels a marking must be brighter than the floor beside it
    "MAX_LINE_WIDTH_PX": 41,       # bright areas wider than this are not lines (odd)
    "MIN_LINE_PIXELS": 12,          # min mask pixels of a stroke in one slice
    "LANE_HALF_WIDTH_PX": 80,     # half lane width at row LANE_WIDTH_REF_Y (pair check, single-line fallback)
    "LANE_WIDTH_REF_Y": 220,       # row where LANE_HALF_WIDTH_PX is measured
    "HORIZON_Y": 125,               # row where the lane lines meet: the lane width scales with (y - HORIZON_Y)
    # lane regularity: only line-shaped, lane-width-apart, temporally stable strokes count
    "NUM_SLICES": 10,               # horizontal slices the band is cut into
    "MIN_LINE_WIDTH_PX": 4,        # strokes narrower than this are noise
    "MAX_STEP_PX": 12,             # max x offset from the predicted position in the next slice
    "MIN_LINE_CONFIDENCE": 0.5,    # min (share of slices covered) x (fit quality) for a lane line
    "FIT_DEGREE": 2,               # 1: straight lines only, 2: straight or turning
    "FIT_TOLERANCE_PX": 4.0,       # max RMS distance of a line's points from its fit
    "MAX_BEND_PX": 30,             # max curvature: deviation from the chord over the band height
    "LANE_WIDTH_TOL_PX": 60,       # max error of the pair's width vs 2 * LANE_HALF_WIDTH_PX
    "MAX_JUMP_PX": 30,             # max distance of a line from its remembered position (0: off)
    "MEMORY_FRAMES": 5,            # frames of position memory per line (0: stateless)
    # steering PID: error in pixels -> steer in deci-degrees
    "KP": 3.0,
    "KI": 0.1,
    "KD": 0.30,
    "STEER_LIMIT": 250,            # deci-degrees (+-25 deg)
    "STEER_SIGN": 1,               # flip to -1 if the car steers away from the centre
    # speed ramp in mm/s (donkeycar-style throttle stepping)
    "BASE_SPEED": 450,
    "SPEED_MIN": 300,
    "SPEED_STEP": 50,
    "RECOVERY_SPEED": 200,         # speed cap while only one line is seen (car likely outside the lane)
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
    "LANE_WIDTH_REF_Y": (0, 269, 1),
    "HORIZON_Y": (0, 269, 1),
    "NUM_SLICES": (2, 20, 1),
    "MIN_LINE_WIDTH_PX": (1, 40, 1),
    "MAX_STEP_PX": (1, 60, 1),
    "MIN_LINE_CONFIDENCE": (0.05, 1.0, 0.05),
    "FIT_DEGREE": (1, 2, 1),
    "FIT_TOLERANCE_PX": (0.5, 20.0, 0.5),
    "MAX_BEND_PX": (0, 120, 1),
    "LANE_WIDTH_TOL_PX": (5, 200, 1),
    "MAX_JUMP_PX": (0, 200, 1),
    "MEMORY_FRAMES": (0, 30, 1),
    "KP": (0.0, 5.0, 0.05),
    "KI": (0.0, 1.0, 0.01),
    "KD": (0.0, 1.0, 0.01),
    "STEER_LIMIT": (0, 250, 5),
    "STEER_SIGN": (-1, 1, 2),
    "BASE_SPEED": (0, 500, 10),
    "SPEED_MIN": (0, 500, 10),
    "SPEED_STEP": (0, 100, 1),
    "RECOVERY_SPEED": (0, 500, 10),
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
    # BASE_SPEED caps the speed ramp: never let SPEED_MIN exceed it
    cfg["SPEED_MIN"] = min(cfg["SPEED_MIN"], cfg["BASE_SPEED"])
    return cfg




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


# a skipped slice (dashed line, occlusion) is allowed inside a chain, two are not
_MAX_GAP_SLICES = 1


LANE_STATES = ("BOTH", "LEFT_ONLY", "RIGHT_ONLY", "NONE")
RESULT_KEYS = ("center", "left", "right", "error", "state", "outside", "leftConfidence", "rightConfidence")


def _expectedHalfWidth(y, cfg):
    """Half lane width in pixels at row y.

    In the camera's perspective the lane width grows linearly from 0 at
    HORIZON_Y; LANE_HALF_WIDTH_PX is its value at LANE_WIDTH_REF_Y.
    """
    scale = max(0.0, y - cfg["HORIZON_Y"]) / max(10.0, cfg["LANE_WIDTH_REF_Y"] - cfg["HORIZON_Y"])
    return cfg["LANE_HALF_WIDTH_PX"] * scale


def _sliceEdges(height, numSlices):
    """Row offsets of the slice boundaries inside a band of the given height."""
    n = _clamp(int(numSlices), 1, height)
    return np.unique(np.linspace(0, height, n + 1).round().astype(int))


def _findCandidates(mask, y0, edges, cfg):
    """Line-like strokes per slice, bottom slice first.

    A stroke is a run of columns whose mask count is at least half the slice
    height (it crosses the slice), with a plausible line width and enough pixels.
    Returns a list (one entry per slice) of lists of {"x", "y"} in frame coordinates.
    """
    minWidth = int(cfg["MIN_LINE_WIDTH_PX"])
    maxWidth = int(cfg["MAX_LINE_WIDTH_PX"])
    minPixels = int(cfg["MIN_LINE_PIXELS"])
    slices = []
    for i in range(len(edges) - 2, -1, -1):
        s0, s1 = int(edges[i]), int(edges[i + 1])
        counts = np.count_nonzero(mask[s0:s1], axis=0)
        stroke = (counts >= max(1, (s1 - s0 + 1) // 2)).astype(np.int8)
        steps = np.diff(np.concatenate(([0], stroke, [0])))
        starts, ends = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
        y = y0 + (s0 + s1 - 1) / 2.0
        cands = []
        for a, b in zip(starts, ends):
            if minWidth <= b - a <= maxWidth and int(counts[a:b].sum()) >= minPixels:
                cands.append({"x": (a + b - 1) / 2.0, "y": y})
        slices.append(cands)
    return slices


def _buildChains(slices, maxStep):
    """Greedy bottom-up chains of candidates, one per starting candidate.

    The next point is the candidate closest to the position extrapolated from the
    last two points (or the last point's x), within maxStep pixels.
    Each chain is a list of (sliceIndex, candidateIndex).
    """
    chains = []
    for k, cands in enumerate(slices):
        for ci in range(len(cands)):
            chain = [(k, ci)]
            gap = 0
            for j in range(k + 1, len(slices)):
                if not slices[j]:
                    gap += 1
                    if gap > _MAX_GAP_SLICES:
                        break
                    continue
                last = slices[chain[-1][0]][chain[-1][1]]
                yNext = slices[j][0]["y"]
                if len(chain) >= 2:
                    prev = slices[chain[-2][0]][chain[-2][1]]
                    slope = (last["x"] - prev["x"]) / (last["y"] - prev["y"])
                    predicted = last["x"] + slope * (yNext - last["y"])
                else:
                    predicted = last["x"]
                dists = [abs(c["x"] - predicted) for c in slices[j]]
                best = int(np.argmin(dists))
                if dists[best] <= maxStep:
                    chain.append((j, best))
                    gap = 0
                else:
                    gap += 1
                    if gap > _MAX_GAP_SLICES:
                        break
            chains.append(chain)
    return chains


def _fitChain(chain, slices, yEval, bandHeight, cfg):
    """Fit x = poly(y - yEval) to a chain; None if it is not a confident lane line.

    confidence = coverage x fit quality, where coverage is the share of slices
    the line appears in and fit quality goes from 1 (perfect fit) to 0.5 (RMS
    error at FIT_TOLERANCE_PX; worse fits are rejected).
    """
    if len(chain) < 2:
        return None
    xs = np.array([slices[k][ci]["x"] for k, ci in chain])
    ys = np.array([slices[k][ci]["y"] for k, ci in chain])
    # keep at least one spare point so a fit is a real check, not an interpolation
    degree = max(1, min(int(cfg["FIT_DEGREE"]), len(chain) - 2))
    coef = np.polyfit(ys - yEval, xs, degree)
    rms = float(np.sqrt(np.mean((np.polyval(coef, ys - yEval) - xs) ** 2)))
    if rms > cfg["FIT_TOLERANCE_PX"]:
        return None
    if degree == 2 and abs(coef[0]) * bandHeight ** 2 / 4.0 > cfg["MAX_BEND_PX"]:
        return None
    confidence = (len(chain) / len(slices)) * (1.0 - rms / (2.0 * cfg["FIT_TOLERANCE_PX"]))
    if confidence < cfg["MIN_LINE_CONFIDENCE"]:
        return None
    return {"chain": chain, "coef": coef, "rms": rms, "confidence": confidence,
            "x": float(coef[-1]), "yEval": yEval,
            "n": len(chain), "yMin": float(ys.min()), "yMax": float(ys.max())}


def _findLines(slices, yEval, bandHeight, cfg):
    """Valid, point-disjoint lane lines, best first."""
    lines = []
    for chain in _buildChains(slices, cfg["MAX_STEP_PX"]):
        line = _fitChain(chain, slices, yEval, bandHeight, cfg)
        if line is not None:
            lines.append(line)
    lines.sort(key=lambda line: -line["confidence"])
    used, kept = set(), []
    for line in lines:
        if used.isdisjoint(line["chain"]):
            kept.append(line)
            used.update(line["chain"])
    return kept


def _xAt(line, y):
    """x of a line's fit at row y."""
    return float(np.polyval(line["coef"], y - line["yEval"]))


def _selectLane(lines, prior, width, yEval, cfg, yCar=None):
    """Pick the best left and right lines. Returns (left, right, gated).

    The best pair about a lane width apart wins; without one, the best single
    line is kept (its side comes from memory, or from the image centre).
    Scores: confidence, minus penalties for the width error and for the
    distance from the remembered positions.
    gated[side] is True when a line was seen on that side but rejected for
    jumping too far from the remembered position. gated["pair"] is True when no
    pair was accepted, but a lane-width pair around the image centre at row
    yCar (the band row closest to the car; default yEval) was seen and
    rejected only for jumping: the car is inside that lane, so the memory is
    likely wrong (e.g. the left line remembered as the right one).
    """
    prior = prior or {}
    priorL, priorR = prior.get("left"), prior.get("right")
    yCar = yEval if yCar is None else yCar
    maxJump = cfg["MAX_JUMP_PX"]
    imageCentre = (width - 1) / 2.0
    halfWidth = _expectedHalfWidth(yEval, cfg)
    # the tolerance is given at LANE_WIDTH_REF_Y and follows the perspective too
    widthTol = cfg["LANE_WIDTH_TOL_PX"] * halfWidth / max(1.0, cfg["LANE_HALF_WIDTH_PX"])
    jumpScale = maxJump if maxJump > 0 else max(1.0, 2.0 * halfWidth)

    def priorOf(side):
        return priorL if side == "left" else priorR

    def gateOk(line, side):
        p = priorOf(side)
        return p is None or maxJump <= 0 or abs(line["x"] - p) <= maxJump

    def naturalSide(line):
        x = line["x"]
        if priorL is not None and priorR is not None:
            return "left" if abs(x - priorL) <= abs(x - priorR) else "right"
        if priorL is not None or priorR is not None:
            side, p = ("left", priorL) if priorL is not None else ("right", priorR)
            if maxJump <= 0 or abs(x - p) <= maxJump:
                return side
            return "right" if x > p else "left"
        return "left" if x < imageCentre else "right"

    def value(line, side):
        p = priorOf(side)
        jump = 0.0 if p is None else abs(line["x"] - p)
        return line["confidence"] - 0.5 * jump / jumpScale

    best, bestScore = (None, None), None
    pairGated = False
    for a in lines:
        for b in lines:
            if a is b or a["x"] >= b["x"]:
                continue
            widthError = abs((b["x"] - a["x"]) - 2.0 * halfWidth)
            if widthError > widthTol:
                continue
            if not gateOk(a, "left") or not gateOk(b, "right"):
                pairGated = pairGated or _xAt(a, yCar) < imageCentre < _xAt(b, yCar)
                continue
            score = value(a, "left") + value(b, "right") - 0.5 * widthError / max(1.0, widthTol)
            if bestScore is None or score > bestScore:
                best, bestScore = (a, b), score

    gated = {"left": False, "right": False, "pair": pairGated and best[0] is None}
    if best[0] is None:
        for line in lines:
            side = naturalSide(line)
            if not gateOk(line, side):
                gated[side] = True
                continue
            score = value(line, side)
            if bestScore is None or score > bestScore:
                best = (line, None) if side == "left" else (None, line)
                bestScore = score
    left, right = best
    gated["left"] = gated["left"] and left is None
    gated["right"] = gated["right"] and right is None
    return left, right, gated


def _polyline(line, y0, y1, halfSlice):
    """Integer points of a line's fit over its own extent, for drawing."""
    top = max(y0, line["yMin"] - halfSlice)
    bottom = min(y1 - 1, line["yMax"] + halfSlice)
    ys = np.linspace(top, bottom, 12)
    xs = np.polyval(line["coef"], ys - line["yEval"])
    return np.stack([xs, ys], axis=1).round().astype(np.int32)


def detectLane(frame, cfg=DEFAULT_CONFIG, debug=False, prior=None):
    """Find the lane centre in a BGR (or grayscale) frame.

    Returns {"center", "left", "right", "error", "state", "outside",
    "leftConfidence", "rightConfidence"}, or None when no line is visible.
    error is the lane centre minus the image centre in pixels (positive: lane
    is to the right). left/right are the line positions at the band's centre
    row, None for a line that was not found. state is one of LANE_STATES;
    outside is "left"/"right" when the single visible line shows the car is
    beyond it, else None. With one line, the centre is that line -/+ the
    expected half lane width.

    prior: optional {"left": x, "right": x} remembered positions (see LaneTracker);
    lines further than MAX_JUMP_PX from them are rejected.

    With debug=True the result also holds "y0", "y1" (band rows), "mask" (the
    band's line mask), "slices" (slice boundary rows), "y_eval", "candidates"
    ([(x, y, side)], side "left"/"right" if the stroke is part of that line, else None), "lines" ({"left"/"right": polyline or None}), "rejected"
    (polylines of valid lines not chosen) and "gated", and a dict with
    center/error None is returned instead of None when no line is visible.
    """
    if frame is None:
        return None
    width = frame.shape[1]
    y0, y1, mask = _bandMask(frame, cfg)
    bandHeight = y1 - y0
    yEval = y0 + (bandHeight - 1) / 2.0
    edges = _sliceEdges(bandHeight, cfg["NUM_SLICES"])
    slices = _findCandidates(mask, y0, edges, cfg)
    lines = _findLines(slices, yEval, bandHeight, cfg)
    # in a turn the lane leaves the image centre at yEval first: judge whether
    # the car is inside a lane at the band's bottom row, the closest to the car
    leftLine, rightLine, gated = _selectLane(lines, prior, width, yEval, cfg, yCar=y1 - 1)

    left = None if leftLine is None else leftLine["x"]
    right = None if rightLine is None else rightLine["x"]
    imageCentre = (width - 1) / 2.0
    halfWidth = _expectedHalfWidth(yEval, cfg)
    outside = None
    if left is not None and right is not None:
        center, state = (left + right) / 2.0, "BOTH"
    elif right is not None:
        center, state = right - halfWidth, "RIGHT_ONLY"
        if right < imageCentre:
            outside = "right"  # the right line is on our left: we are beyond it
    elif left is not None:
        center, state = left + halfWidth, "LEFT_ONLY"
        if left > imageCentre:
            outside = "left"
    else:
        center, state = None, "NONE"

    if center is None and not debug:
        return None
    result = {
        "center": center,
        "left": left,
        "right": right,
        "error": None if center is None else center - imageCentre,
        "state": state,
        "outside": outside,
        "leftConfidence": None if leftLine is None else leftLine["confidence"],
        "rightConfidence": None if rightLine is None else rightLine["confidence"],
    }
    if debug:
        halfSlice = bandHeight / (2.0 * max(1, len(slices)))
        sideOf = {}
        for side, line in (("left", leftLine), ("right", rightLine)):
            if line is not None:
                sideOf.update({point: side for point in line["chain"]})
        result.update({
            "y0": y0,
            "y1": y1,
            "mask": mask,
            "slices": [y0 + int(e) for e in edges],
            "y_eval": yEval,
            "gated": gated,
            "candidates": [
                (c["x"], c["y"], sideOf.get((k, ci)))
                for k, cands in enumerate(slices) for ci, c in enumerate(cands)
            ],
            "lines": {
                "left": None if leftLine is None else _polyline(leftLine, y0, y1, halfSlice),
                "right": None if rightLine is None else _polyline(rightLine, y0, y1, halfSlice),
            },
            "rejected": [
                _polyline(line, y0, y1, halfSlice)
                for line in lines if line is not leftLine and line is not rightLine
            ],
        })
    return result


class LaneTracker:
    """detectLane with a short memory of where each line was.

    Keeps the last MEMORY_FRAMES accepted positions per line; their median is
    the prior passed to detectLane, so a line may not jump more than
    MAX_JUMP_PX between frames, and a single line keeps its identity (left or
    right) while it slides across the image. If a side keeps being rejected, or
    is not seen while the other line is, for MEMORY_FRAMES frames in a row its
    memory is dropped (relock). All memory is dropped when a lane-width pair
    around the image centre (at the band's bottom row: the car is inside that
    lane) is rejected by the memory for MEMORY_FRAMES frames
    in a row (the memory has a line on the wrong side, which would otherwise
    keep being accepted), and after MAX_MISSED_FRAMES frames without a lane.
    """

    def __init__(self, cfg=DEFAULT_CONFIG):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        size = max(1, int(self.cfg["MEMORY_FRAMES"]))
        self.history = {"left": deque(maxlen=size), "right": deque(maxlen=size)}
        self.rejectStreak = {"left": 0, "right": 0}
        self.unseenStreak = {"left": 0, "right": 0}
        self.pairRejectStreak = 0
        self.missed = 0

    def setConfig(self, cfg):
        self.cfg = dict(cfg)
        self.reset()

    def prior(self):
        if int(self.cfg["MEMORY_FRAMES"]) <= 0:
            return None
        return {side: float(np.median(h)) if h else None for side, h in self.history.items()}

    def _age(self, side, streak, memory):
        streak[side] += 1
        if streak[side] >= memory:
            self.history[side].clear()
            self.rejectStreak[side] = self.unseenStreak[side] = 0

    def update(self, frame, debug=False):
        """Detect the lane in frame and update the memory; same result as detectLane."""
        result = detectLane(frame, self.cfg, debug=True, prior=self.prior())
        if result is None:
            return None
        memory = int(self.cfg["MEMORY_FRAMES"])
        if memory > 0:
            for side in ("left", "right"):
                if result[side] is not None:
                    self.history[side].append(result[side])
                    self.rejectStreak[side] = 0
                    self.unseenStreak[side] = 0
                elif result["gated"][side]:
                    self._age(side, self.rejectStreak, memory)
                elif result["center"] is not None:
                    # only the other line is seen: a stale position must not
                    # claim it. With no lane at all, MAX_MISSED_FRAMES applies.
                    self._age(side, self.unseenStreak, memory)
            # after the update above, so the line on the wrong side is cleared too
            self.pairRejectStreak = self.pairRejectStreak + 1 if result["gated"]["pair"] else 0
            if self.pairRejectStreak >= memory:
                for side in ("left", "right"):
                    self.history[side].clear()
                    self.rejectStreak[side] = self.unseenStreak[side] = 0
                self.pairRejectStreak = 0
        if result["center"] is None:
            self.missed += 1
            if self.missed >= int(self.cfg["MAX_MISSED_FRAMES"]):
                self.reset()
        else:
            self.missed = 0

        if debug:
            return result
        if result["center"] is None:
            return None
        return {key: result[key] for key in RESULT_KEYS}


def drawLaneOverlay(frame, lane):
    """Draw a detectLane(..., debug=True) result onto a BGR frame in place.

    Yellow: detection band and slices. Green tint: mask pixels. Dots: strokes
    (grey unused, blue/red part of the left/right line). Grey curves: line-shaped
    strokes that were not chosen. Blue/red curves: left/right line fits.
    Cyan ticks: row where positions are measured. Green marker: lane centre.
    White marker: image centre.
    """
    if frame is None or lane is None or frame.ndim != 3:
        return frame
    width = frame.shape[1]
    y0, y1, mask = lane["y0"], lane["y1"], lane["mask"]

    band = frame[y0:y1]
    hit = mask > 0
    band[hit] = (0.4 * band[hit] + 0.6 * np.array((0, 255, 0))).astype(np.uint8)
    for y in lane.get("slices", [])[1:-1]:
        cv2.line(frame, (0, y), (width - 1, y), (0, 140, 140), 1)
    cv2.rectangle(frame, (0, y0), (width - 1, y1 - 1), (0, 255, 255), 1)

    for points in lane.get("rejected", []):
        cv2.polylines(frame, [points.reshape(-1, 1, 2)], False, (150, 150, 150), 1, cv2.LINE_AA)

    colors = {"left": (255, 0, 0), "right": (0, 0, 255)}
    lines = lane.get("lines", {})
    for key, color in colors.items():
        points = lines.get(key)
        if points is not None:
            cv2.polylines(frame, [points.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
        elif lane[key] is not None:
            x = int(round(lane[key]))
            cv2.line(frame, (x, y0), (x, y1 - 1), color, 2)
        confidence = lane.get(key + "Confidence")
        if lane[key] is not None and confidence is not None:
            x = int(round(_clamp(lane[key], 0, width - 30)))
            cv2.putText(frame, f"{confidence:.2f}", (x + 4, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        color, 1, cv2.LINE_AA)

    for x, y, side in lane.get("candidates", []):
        color = colors.get(side, (170, 170, 170))
        cv2.circle(frame, (int(round(x)), int(round(y))), 2, color, -1)

    if "y_eval" in lane:
        ye = int(round(lane["y_eval"]))
        cv2.line(frame, (0, ye), (8, ye), (255, 255, 0), 2)
        cv2.line(frame, (width - 9, ye), (width - 1, ye), (255, 255, 0), 2)

    imageCentre = int(round((width - 1) / 2.0))
    cv2.line(frame, (imageCentre, y1), (imageCentre, y1 + 10), (255, 255, 255), 2)
    state = lane.get("state", "NONE" if lane["center"] is None else "")
    if lane["center"] is not None:
        cx = int(round(_clamp(lane["center"], 0, width - 1)))
        cv2.drawMarker(frame, (cx, y1 + 5), (0, 255, 0), cv2.MARKER_TRIANGLE_UP, 12, 2)
        label = f"{state} err {lane['error']:+.0f}px"
    else:
        label = "NONE: no lane"
    labelY = max(y0 - 6, 12)
    cv2.putText(frame, label, (5, labelY), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    if lane.get("outside"):
        cv2.putText(frame, f"OUTSIDE {lane['outside'].upper()}", (width - 150, labelY),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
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
