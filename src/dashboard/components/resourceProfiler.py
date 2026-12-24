"""Records Raspberry Pi and NUCLEO resource usage while the car is in AUTO.

Entering AUTO starts a run, leaving it finishes the run: every metric is then
reduced to peak / average / median. Finished runs are kept in memory (newest
first) and saved as JSON under ``save_dir`` so they survive a restart.

No Flask or Socket.IO dependency: processDashboard feeds the samples and the
current mode, and emits the results.
"""

import json
import os
import statistics
import threading
import time
import uuid
from datetime import datetime

from src.utils.logConfig import get_logger

RECORD_MODE = "AUTO"

METRICS = ("rpi_cpu", "rpi_ram", "rpi_ram_mb", "nucleo_heap", "nucleo_stack")


def _to_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or result in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return result


class ResourceProfiler:
    def __init__(self, save_dir, max_runs=20, clock=time.time):
        self.save_dir = save_dir
        self.max_runs = max_runs
        self.clock = clock
        self.logger = get_logger("Resource Profiler")
        self._lock = threading.Lock()
        self._mode = None
        self._recording = False
        self._closed = False
        self._startedAt = None
        self._samples = {name: [] for name in METRICS}
        self._live = {name: None for name in METRICS}
        self._runs = self._load_runs()

    # ------------------------------------------------------------------ stats
    @staticmethod
    def summarize(values):
        values = [v for v in (_to_float(x) for x in values) if v is not None]
        if not values:
            return None
        return {
            "peak": max(values),
            "average": statistics.fmean(values),
            "median": statistics.median(values),
            "samples": len(values),
        }

    # ------------------------------------------------------------------ modes
    def update_mode(self, mode_name):
        """Feed the current mode. Returns ("started"|"finished"|None, payload)."""
        with self._lock:
            if self._closed:
                return None, None
            previous, self._mode = self._mode, mode_name
            if mode_name == previous:
                return None, None
            if mode_name == RECORD_MODE and not self._recording:
                self._start()
                return "started", self._status()
            if mode_name != RECORD_MODE and self._recording:
                run = self._finish(mode_name)
                return "finished", run
            return None, None

    def close(self, end_mode="SHUTDOWN"):
        """Finish and save the active run, if any, and return it.

        No run can start afterwards: the shared mode may still be AUTO while the
        application shuts down. Safe to call more than once.
        """
        with self._lock:
            self._closed = True
            return self._finish(end_mode) if self._recording else None

    def _start(self):
        self._recording = True
        self._startedAt = self.clock()
        self._samples = {name: [] for name in METRICS}
        self._live = {name: None for name in METRICS}

    def _finish(self, end_mode):
        endedAt = self.clock()
        self._recording = False
        run = {
            # random suffix: two runs started in the same second must not share an id/file
            "id": datetime.fromtimestamp(self._startedAt).strftime("%Y-%m-%d_%H-%M-%S") + f"_{uuid.uuid4().hex[:6]}",
            "startedAt": self._startedAt,
            "endedAt": endedAt,
            "durationS": max(0.0, endedAt - self._startedAt),
            "endMode": end_mode,
            "metrics": {name: self.summarize(v for _, v in self._samples[name]) for name in METRICS},
        }
        self._runs.insert(0, run)
        del self._runs[self.max_runs:]
        self._save(run)
        return run

    # ---------------------------------------------------------------- samples
    def _add(self, name, value):
        value = _to_float(value)
        if value is None:
            return
        self._samples[name].append((self.clock(), value))
        self._live[name] = value

    def add_rpi_sample(self, cpu, ram_percent, ram_used_mb):
        with self._lock:
            if not self._recording:
                return
            self._add("rpi_cpu", cpu)
            self._add("rpi_ram", ram_percent)
            self._add("rpi_ram_mb", ram_used_mb)

    def add_nucleo_sample(self, heap, stack):
        with self._lock:
            if not self._recording:
                return
            self._add("nucleo_heap", heap)
            self._add("nucleo_stack", stack)

    # ---------------------------------------------------------------- queries
    @property
    def recording(self):
        return self._recording

    def _status(self):
        return {
            "recording": self._recording,
            "startedAt": self._startedAt if self._recording else None,
            "elapsedS": (self.clock() - self._startedAt) if self._recording else 0.0,
            "samples": {name: len(self._samples[name]) for name in METRICS} if self._recording
                       else {name: 0 for name in METRICS},
            "live": dict(self._live) if self._recording else {name: None for name in METRICS},
        }

    def status(self):
        with self._lock:
            return self._status()

    def runs(self):
        with self._lock:
            return [dict(run) for run in self._runs]

    # ------------------------------------------------------------ persistence
    def _save(self, run):
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(self.save_dir, f"{run['id']}.json")
            with open(path, "w") as f:
                json.dump(run, f, indent=2)
        except OSError as e:
            self.logger.error(f"Could not save resource profile ({e})")

    def _load_runs(self):
        if not os.path.isdir(self.save_dir):
            return []
        runs = []
        for name in os.listdir(self.save_dir):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.save_dir, name)) as f:
                    run = json.load(f)
                if not isinstance(run, dict) or "startedAt" not in run or "metrics" not in run:
                    raise ValueError("missing fields")
                runs.append(run)
            except (OSError, ValueError) as e:
                self.logger.warning(f"Skipping resource profile {name} ({e})")
        runs.sort(key=lambda r: r.get("startedAt", 0), reverse=True)
        return runs[:self.max_runs]
