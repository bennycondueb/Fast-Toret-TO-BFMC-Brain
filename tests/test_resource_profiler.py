import json

import pytest

from src.dashboard.components.resourceProfiler import ResourceProfiler


class FakeClock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def profiler(tmp_path, clock):
    return ResourceProfiler(str(tmp_path), clock=clock)


def test_summarize_odd_and_even():
    assert ResourceProfiler.summarize([1, 5, 3]) == {"peak": 5, "average": 3, "median": 3, "samples": 3}
    s = ResourceProfiler.summarize(["10.5", "20", 30, 40])
    assert s["peak"] == 40 and s["median"] == 25 and s["average"] == pytest.approx(25.125)
    assert s["samples"] == 4


def test_summarize_empty_and_bad_values():
    assert ResourceProfiler.summarize([]) is None
    assert ResourceProfiler.summarize(["abc", None]) is None
    assert ResourceProfiler.summarize(["abc", 2])["samples"] == 1


def test_auto_run_lifecycle(profiler, clock):
    assert profiler.update_mode("DEFAULT") == (None, None)
    profiler.add_rpi_sample(99, 99, 999)  # not recording: ignored

    event, status = profiler.update_mode("AUTO")
    assert event == "started" and status["recording"]
    assert profiler.update_mode("AUTO") == (None, None)

    for cpu in (10, 30, 20):
        clock.t += 1
        profiler.add_rpi_sample(cpu, 50, 1024)
    profiler.add_nucleo_sample("12.5", "40.0")
    profiler.add_nucleo_sample("abc", "41.0")
    assert profiler.status()["samples"]["rpi_cpu"] == 3

    clock.t += 2
    event, run = profiler.update_mode("MANUAL")
    assert event == "finished"
    assert run["durationS"] == 5 and run["endMode"] == "MANUAL"
    assert run["metrics"]["rpi_cpu"] == {"peak": 30, "average": 20, "median": 20, "samples": 3}
    assert run["metrics"]["nucleo_heap"]["samples"] == 1
    assert run["metrics"]["nucleo_stack"]["peak"] == 41.0
    assert not profiler.status()["recording"]

    profiler.add_rpi_sample(1, 1, 1)  # after the run: ignored
    assert profiler.update_mode("DEFAULT") == (None, None)
    assert len(profiler.runs()) == 1


def test_stop_finishes_run_and_empty_metrics(profiler):
    profiler.update_mode("AUTO")
    event, run = profiler.update_mode("STOP")
    assert event == "finished"
    assert all(value is None for value in run["metrics"].values())


def test_persistence_and_cap(tmp_path, clock):
    p = ResourceProfiler(str(tmp_path), max_runs=2, clock=clock)
    for _ in range(3):
        p.update_mode("AUTO")
        p.add_rpi_sample(5, 6, 7)
        clock.t += 10
        p.update_mode("MANUAL")
    assert len(p.runs()) == 2
    assert len(list(tmp_path.glob("*.json"))) == 3

    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "other.json").write_text(json.dumps([1, 2]))
    reloaded = ResourceProfiler(str(tmp_path), max_runs=2, clock=clock)
    runs = reloaded.runs()
    assert [r["id"] for r in runs] == [r["id"] for r in p.runs()]
    assert runs[0]["startedAt"] > runs[1]["startedAt"]


def test_save_failure_does_not_raise(tmp_path, clock):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    p = ResourceProfiler(str(blocker / "sub"), clock=clock)
    p.update_mode("AUTO")
    event, _ = p.update_mode("MANUAL")
    assert event == "finished" and len(p.runs()) == 1


def test_runs_in_the_same_second_get_distinct_ids(tmp_path, clock):
    p = ResourceProfiler(str(tmp_path), clock=clock)
    ids = []
    for _ in range(2):
        p.update_mode("AUTO")
        clock.t += 0.1
        ids.append(p.update_mode("MANUAL")[1]["id"])
    assert ids[0] != ids[1]
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_close_during_auto_saves_the_run_once(profiler, clock, tmp_path):
    profiler.update_mode("AUTO")
    clock.t += 4
    profiler.add_rpi_sample(20, 50, 1024)

    run = profiler.close()
    assert run["endMode"] == "SHUTDOWN" and run["durationS"] == 4
    assert profiler.close() is None
    # the shared mode is still AUTO during shutdown: no new run may start
    assert profiler.update_mode("AUTO") == (None, None)
    assert not profiler.recording

    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["endMode"] == "SHUTDOWN"


def test_close_when_idle_saves_nothing(profiler, tmp_path):
    profiler.update_mode("MANUAL")
    assert profiler.close() is None
    assert list(tmp_path.glob("*.json")) == []
