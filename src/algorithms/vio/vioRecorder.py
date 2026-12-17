"""Records the raw VIO inputs for offline tuning with scripts/vioReplay.py.

A log is a folder runtime/vio_logs/<date-time>/ holding:
    events.jsonl   one JSON object per input, in arrival order:
                   {"type": "imu", ...ImuSample}
                   {"type": "frame", "t": capture time, "file": "frames/000001.png"}
                   {"type": "speed" | "steer", "t": arrival time, "value": ...}
                   {"type": "reset", "t": ..., "value": ...}
                   {"type": "flush", "t": ...}  (buffered IMU fused without a frame)
    frames/        grey PNG frames (lossless, so replays match the car)
    calibration.yaml  copy of the calibration in use
"""

import json
import os
from datetime import datetime

import cv2


class VioRecorder:
    def __init__(self, rootDir, calib=None):
        self.dir = os.path.join(rootDir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        self.framesDir = os.path.join(self.dir, "frames")
        os.makedirs(self.framesDir, exist_ok=True)
        self._events = open(os.path.join(self.dir, "events.jsonl"), "w", encoding="utf-8")
        self._frameCount = 0
        if calib is not None:
            from src.algorithms.vio.vioConfig import save_calibration

            save_calibration({k: v for k, v in calib.items() if k != "nominal"}, os.path.join(self.dir, "calibration.yaml"))

    def _write(self, event):
        self._events.write(json.dumps(event) + "\n")

    def imu(self, sample):
        self._write({"type": "imu", **sample})

    def value(self, kind, t, value):
        self._write({"type": kind, "t": t, "value": value})

    def frame(self, frame, t):
        self._frameCount += 1
        name = os.path.join("frames", f"{self._frameCount:06d}.png")
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(os.path.join(self.dir, name), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        self._write({"type": "frame", "t": t, "file": name})

    def close(self):
        if not self._events.closed:
            self._events.close()


def read_log(logDir):
    """Yields the events of a log, in order."""
    with open(os.path.join(logDir, "events.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
