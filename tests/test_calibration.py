"""Unit tests for the pure logic in the calibration component.

Calibration turns measured wheel positions into a steering angle + speed and
persists calibration runs to disk. The geometry (`calculate_actual_steer_speed`)
and the measurement save/load/validate paths are pure and are tested here with
mocked queues/socketio. So is the generated firmware header
(calibration_data.hpp): its contents, its fixed-point accuracy, a g++ build of
it (skipped without g++) and the downloaded zip. The Nucleo I/O is out of scope.

Requires scipy (declared in requirements.txt); skipped if it isn't installed.
"""

import json

import pytest

pytest.importorskip("scipy")  # calibration.py imports scipy at module load.

from unittest.mock import MagicMock  # noqa: E402

from src.dashboard.components.calibration import Calibration  # noqa: E402


@pytest.fixture
def calib():
    queues = {name: MagicMock() for name in ("Critical", "Warning", "General", "Config", "Log")}
    return Calibration(queues, MagicMock())


# --------------------------------------------------------------------------- #
# calculate_actual_steer_speed  (pure geometry)
# --------------------------------------------------------------------------- #
def test_straight_line_gives_zero_steer(calib):
    # Equal front/back x and a centred back-right -> the car went straight.
    steer, speed = calib.calculate_actual_steer_speed(100, 0, 0, 10)
    assert steer == 0
    # 100 mm over dt=10 deciseconds (=1 s) -> 100 mm/s.
    assert speed == pytest.approx(100.0)


def test_zero_dt_yields_zero_speed(calib):
    steer, speed = calib.calculate_actual_steer_speed(100, 0, 0, 0)
    assert steer == 0
    assert speed == 0


def test_turning_produces_positive_angle_and_finite_speed(calib):
    import math

    steer, speed = calib.calculate_actual_steer_speed(100, 20, 60, 10)
    assert steer > 0
    assert math.isfinite(speed)


def test_out_of_range_geometry_is_clamped_not_crashed(calib):
    # x_front_right far larger than the wheelbase would drive H_vec_x > 1 and
    # blow up sqrt(1 - x^2); the code clamps instead of raising.
    steer, speed = calib.calculate_actual_steer_speed(100, 0, 10000, 10)
    import math
    assert math.isfinite(steer)


# --------------------------------------------------------------------------- #
# _normalize_measurement_id
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("  My Run!! ", "my_run"),
    ("left-right_1", "left-right_1"),
    ("***", "calibration"),
    ("", "calibration"),
])
def test_normalize_measurement_id(calib, raw, expected):
    assert calib._normalize_measurement_id(raw) == expected


# --------------------------------------------------------------------------- #
# collect_calibration_points
# --------------------------------------------------------------------------- #
def test_collect_points_empty_when_no_measurements(calib):
    # Fresh template has all actual* values as None -> nothing collected.
    assert calib.collect_calibration_points("Steer") == []
    assert calib.collect_calibration_points("Speed") == []


# --------------------------------------------------------------------------- #
# save / load / validate roundtrip
# --------------------------------------------------------------------------- #
@pytest.fixture
def calib_with_tmpdir(calib, tmp_path, monkeypatch):
    monkeypatch.setattr(calib, "_get_saved_measurements_dir", lambda: str(tmp_path))
    return calib, tmp_path


def test_save_requires_a_name(calib_with_tmpdir):
    calib, _ = calib_with_tmpdir
    with pytest.raises(ValueError):
        calib.save_measurements("   ")


def test_save_then_load_roundtrip(calib_with_tmpdir):
    calib, tmp_path = calib_with_tmpdir

    # Give the run some completion state so the roundtrip is observable.
    calib.left_completed = True
    calib.steering_offset = 1.5

    result = calib.save_measurements("My Calibration")
    saved_id = result["measurement"]["id"]
    assert (tmp_path / f"{saved_id}.json").exists()

    # Reset state, then load the file back and confirm it is restored.
    calib.left_completed = False
    calib.steering_offset = 0
    loaded = calib.load_measurements(saved_id)
    assert loaded["measurement"]["id"] == saved_id
    assert loaded["calibration"]["left"] is True
    assert calib.steering_offset == pytest.approx(1.5)


def test_load_missing_measurement_raises(calib_with_tmpdir):
    calib, _ = calib_with_tmpdir
    with pytest.raises(FileNotFoundError):
        calib.load_measurements("does-not-exist")


def test_validate_rejects_non_dict_payload(calib):
    with pytest.raises(ValueError):
        calib._validate_saved_measurement(["not", "a", "dict"])


def test_validate_rejects_wrong_calibration_mode(calib):
    with pytest.raises(ValueError):
        calib._validate_saved_measurement({"calibrationMode": "advanced"})


def test_validate_rejects_missing_commands(calib):
    with pytest.raises(ValueError):
        calib._validate_saved_measurement({"calibrationMode": "basic"})


def test_saved_file_is_valid_json(calib_with_tmpdir):
    calib, tmp_path = calib_with_tmpdir
    result = calib.save_measurements("roundtrip")
    saved_id = result["measurement"]["id"]
    with open(tmp_path / f"{saved_id}.json", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["name"] == "roundtrip"
    assert payload["calibrationMode"] == "basic"


# --------------------------------------------------------------------------- #
# calibration_data.hpp (header for the Nucleo firmware) and its zip
# --------------------------------------------------------------------------- #
import base64  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import PPoly  # noqa: E402

TEST_MEASUREMENTS = Path(__file__).resolve().parents[1] / "runtime" / "calibration" / "measurements" / "test.json"
HEADER_ARCNAME = "include/drivers/calibration_data.hpp"


def eval_cubic_spline(x, knots, coeffs, scale):
    """Python mirror of utils::evalCubicSpline (Embedded_Platform include/utils/cubicspline.hpp)."""
    n_seg = len(coeffs)
    x = min(max(x, knots[0]), knots[n_seg])
    segment = n_seg - 1
    for i in range(n_seg):
        if x <= knots[i + 1]:
            segment = i
            break
    dx = x - knots[segment]
    a, b, c, d = coeffs[segment]
    y = ((a * dx + b) * dx + c) * dx + d
    y = y + scale // 2 if y >= 0 else y - scale // 2
    quotient = abs(y) // scale  # C++ integer division truncates toward zero
    return quotient if y >= 0 else -quotient


def parse_header(text):
    """Read the constants of a generated calibration_data.hpp."""
    def scalar(name):
        return re.search(rf"\b{name} = ([^;]+);", text).group(1).strip()

    def ints(name):
        body = re.search(rf"\b{name}\[[^=]*= \{{(.*?)\}};", text, re.S).group(1)
        return [int(v) for v in re.findall(r"-?\d+(?=LL)", body)]

    parsed = {"scale": 1 << int(re.search(r"kScale = 1LL << (\d+);", text).group(1))}
    for axis in ("Speed", "Steer"):
        coeffs = ints(f"k{axis}Coeffs")
        parsed[axis] = {
            "calibrated": scalar(f"k{axis}Calibrated"),
            "inf": int(scalar(f"k{axis}InfLimit")),
            "sup": int(scalar(f"k{axis}SupLimit")),
            "segments": int(scalar(f"k{axis}Segments")),
            "knots": ints(f"k{axis}Knots"),
            "coeffs": [coeffs[i:i + 4] for i in range(0, len(coeffs), 4)],
        }
    return parsed


@pytest.fixture
def calib_include_tmp(calib, tmp_path, monkeypatch):
    include_dir = tmp_path / "include"
    monkeypatch.setattr(calib, "_get_calibration_include_dir", lambda: str(include_dir))
    return calib, include_dir


@pytest.fixture
def calib_measured(calib_include_tmp):
    calib, include_dir = calib_include_tmp
    calib._apply_loaded_measurements(json.loads(TEST_MEASUREMENTS.read_text(encoding="utf-8")))
    return calib, include_dir


def test_header_from_measurements(calib_measured):
    calib, include_dir = calib_measured
    path = Path(calib.render_calibration_header())
    assert path == include_dir / "drivers" / "calibration_data.hpp"
    header = parse_header(path.read_text(encoding="utf-8"))

    for axis in ("Speed", "Steer"):
        data = header[axis]
        assert data["calibrated"] == "true"
        assert len(data["knots"]) == data["segments"] + 1
        assert len(data["coeffs"]) == data["segments"]
        assert data["knots"] == sorted(data["knots"])

    assert -550 <= header["Speed"]["inf"] < 0 < header["Speed"]["sup"] <= 550
    assert -272 <= header["Steer"]["inf"] < 0 < header["Steer"]["sup"] <= 272
    # max measured angles shifted by the steering offset, in deci-degrees
    offset = int(calib.steering_offset * 10)
    assert header["Steer"]["inf"] == int(-calib.max_angle_left * 10) + offset
    assert header["Steer"]["sup"] == int(calib.max_angle_right * 10) + offset


def test_header_without_measurements_is_uncalibrated(calib_include_tmp):
    calib, _ = calib_include_tmp
    header = parse_header(Path(calib.render_calibration_header()).read_text(encoding="utf-8"))
    assert header["Speed"]["calibrated"] == "false"
    assert header["Steer"]["calibrated"] == "false"
    assert (header["Speed"]["inf"], header["Speed"]["sup"]) == (-500, 500)
    assert (header["Steer"]["inf"], header["Steer"]["sup"]) == (0, 0)
    # the placeholder spline gives the neutral pulse width
    assert eval_cubic_spline(0, header["Speed"]["knots"], header["Speed"]["coeffs"], header["scale"]) == 1491
    assert eval_cubic_spline(0, header["Steer"]["knots"], header["Steer"]["coeffs"], header["scale"]) == 1500


@pytest.mark.parametrize("axis", ["Speed", "Steer"])
def test_fixed_point_spline_matches_fit(calib_measured, axis):
    calib, _ = calib_measured
    spline = calib.fit_cubic_spline(calib.collect_calibration_points(axis, use_scaling=True), axis)[0]
    pchip = PPoly(np.array(spline["coefficients"]).T, np.array(spline["knots"]))

    header = parse_header(Path(calib.render_calibration_header()).read_text(encoding="utf-8"))
    knots, coeffs = header[axis]["knots"], header[axis]["coeffs"]
    for x in range(knots[0], knots[-1] + 1):
        assert abs(eval_cubic_spline(x, knots, coeffs, header["scale"]) - float(pchip(x))) <= 2, x


# Copy of utils::evalCubicSpline (Embedded_Platform include/utils/cubicspline.hpp).
CPP_HARNESS = r"""
#include <cstdio>
#include "drivers/calibration_data.hpp"

static int64_t evalCubicSpline(int64_t x, const int64_t* knots, const int64_t (*coeffs)[4], int nSeg, int64_t scale)
{
    if (x < knots[0]) x = knots[0];
    if (x > knots[nSeg]) x = knots[nSeg];
    int segment = nSeg - 1;
    for (int i = 0; i < nSeg; i++)
    {
        if (x <= knots[i + 1])
        {
            segment = i;
            break;
        }
    }
    const int64_t dx = x - knots[segment];
    const int64_t* c = coeffs[segment];
    const int64_t y = ((c[0] * dx + c[1]) * dx + c[2]) * dx + c[3];
    return (y >= 0 ? y + scale / 2 : y - scale / 2) / scale;
}

namespace K = drivers::calib;

int main()
{
    for (int64_t x = K::kSpeedKnots[0] - 20; x <= K::kSpeedKnots[K::kSpeedSegments] + 20; x++)
        printf("Speed %lld %lld\n", (long long)x, (long long)evalCubicSpline(
            x, K::kSpeedKnots, K::kSpeedCoeffs, K::kSpeedSegments, K::kScale));
    for (int64_t x = K::kSteerKnots[0] - 20; x <= K::kSteerKnots[K::kSteerSegments] + 20; x++)
        printf("Steer %lld %lld\n", (long long)x, (long long)evalCubicSpline(
            x, K::kSteerKnots, K::kSteerCoeffs, K::kSteerSegments, K::kScale));
    return K::kCalibFormatVersion == 1 ? 0 : 1;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
@pytest.mark.parametrize("measured", [True, False], ids=["measured", "uncalibrated"])
def test_header_compiles_and_matches_python(calib_include_tmp, tmp_path, measured):
    calib, include_dir = calib_include_tmp
    if measured:
        calib._apply_loaded_measurements(json.loads(TEST_MEASUREMENTS.read_text(encoding="utf-8")))
    header = parse_header(Path(calib.render_calibration_header()).read_text(encoding="utf-8"))

    source = tmp_path / "harness.cpp"
    binary = tmp_path / "harness"
    source.write_text(CPP_HARNESS, encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++14", "-Wall", "-Wextra", "-I", str(include_dir), str(source), "-o", str(binary)],
        check=True, capture_output=True, text=True,
    )
    output = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout

    lines = output.splitlines()
    assert lines
    for line in lines:
        axis, x, pwm = line.split()
        data = header[axis]
        assert int(pwm) == eval_cubic_spline(int(x), data["knots"], data["coeffs"], header["scale"]), line


def test_save_calibration_sends_zip_with_only_the_header(calib_measured):
    calib, include_dir = calib_measured
    stale = include_dir / "drivers" / "speedingmotor.cpp"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale", encoding="utf-8")

    calib.handle_calibration_signal({"Action": "save_calibration"}, "sid")

    payload = calib.socketio.emit.call_args.args[1]
    assert payload["action"] == "calibration_saved"
    assert payload["success"] is True
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload["zipData"]))) as archive:
        assert archive.namelist() == [HEADER_ARCNAME]
        assert b"kSpeedCalibrated = true;" in archive.read(HEADER_ARCNAME)
