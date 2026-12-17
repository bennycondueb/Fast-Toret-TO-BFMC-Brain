# VIO calibration

The visual-inertial odometry (VIO) measures distances by looking at the floor, so it needs to know two things about the camera:

1. **Intrinsics:** how the lens projects the world onto the image (focal length, optical centre, distortion).
2. **Ground pose:** where the camera sits above the floor (height, tilt, position on the car). This sets the metric scale: if the height is 5 % wrong, every VIO distance is 5 % wrong.

Both are stored in `runtime/vio/calibration.yaml`. Without this file VIO still runs, using placeholder values, and logs a warning that its distances are not reliable.

Calibrate once per car. Redo it if the camera is moved, re-mounted or refocused.

## Before you start

- **Stop `main.py`.** Only one program can use the camera at a time.
- Run every command **from the repo root**, on the Pi.
- Do the **intrinsics first**: the ground step needs them.
- Don't change `LensPosition` in `GEOMETRY_CAMERA_CONTROLS` ([threadCamera.py](../../src/hardware/camera/threads/threadCamera.py)) afterwards: the intrinsics are only valid at the focus they were measured with.

## The chessboard

One board works for both steps.

| | |
|---|---|
| Pattern | 10 × 7 squares = **9 × 6 inner corners** (`--pattern 9x6`) |
| Square size | **25 mm** (`--square 0.025`), so 250 × 175 mm, fits on A4 |
| Mounting | glued **flat** on something rigid (foam board, plywood) |

- **Measure the printed squares with a ruler.** Printers often scale the page slightly. Pass the measured size, e.g. `--square 0.0247`; every VIO distance scales with it.
- `--pattern` counts **inner corners** (where four squares meet), not squares.
- If the board is never detected in step 2 (it looks too squashed), print 30 mm squares at 8 × 6 squares instead and pass `--pattern 7x5 --square 0.030`.

## Step 1: intrinsics

```bash
python scripts/vioCalibrateIntrinsics.py --capture 25 --save-dir runtime/vio/intrinsics_images
```

The script takes 25 pictures, one every 2 seconds, and prints `ok` or `board not found` for each. Between shots, move the board to a new pose:

- cover the **whole image**, the corners included, and especially the **lower half**, where the floor is;
- vary the **distance** (about 0.3 to 1 m) and **tilt** the board (up to about 45°) in different directions;
- keep it still while each shot is taken, so it isn't blurred.

You need at least 10 usable views; 20+ is better. At the end the script prints the **RMS reprojection error**:

| RMS | Meaning |
|---|---|
| < 0.5 px | good |
| 0.5 to 1 px | usable; better with more varied views |
| > 1 px | redo it: blurred shots, a board that isn't flat, or a wrong `--square` |

To re-run the calibration on the saved pictures without taking new ones:

```bash
python scripts/vioCalibrateIntrinsics.py --images "runtime/vio/intrinsics_images/*.png"
```

## Step 2: ground pose

### 1. Mark the car's reference lines on the floor

Put the car on the track (flat floor), wheels straight. Mark two lines on the floor with tape or pencil:

- **Rear axle line:** joins the points directly below the centres of the two rear wheel hubs.
- **Centre line:** the car's long axis, halfway between the left and right wheels.

### 2. Lay the board down

- Flat on the floor in front of the car, **completely visible** to the camera.
- **Long side across the car.**
- Edges **parallel / perpendicular to the centre line**. A 1° misalignment gives a 1° camera yaw error.
- Start with the board centre about **0.55 to 0.65 m in front of the rear axle**. Closer, part of the board drops out of the image; farther, the squares become too squashed to detect.

### 3. Measure the board centre

The board centre is the middle of the printed squares (ignore the white margin; draw the two diagonals if that helps). Measure two numbers:

- `--x`: metres **forward** from the rear axle line to the board centre;
- `--y`: metres **left** of the centre line (negative if the board is to the right). Placing the board on the centre line gives `--y 0`.

### 4. Run

```bash
python scripts/vioCalibrateGround.py --x 0.60 --y 0.0 --capture
```

The script also saves the picture it used as `ground_calibration.png`. It prints the result, for example:

```
reprojection RMS: 0.21 px
height 213.4 mm, pitch 16.82 deg, roll 0.31 deg, yaw -0.94 deg, position x 118.0 mm y 4.2 mm
```

Check that these values make sense: measure the camera's height with a ruler and compare.

### 5. Repeat to check

Run it again with the board in 2 to 3 other places, e.g. `--x 0.55` and `--x 0.65`, or `--y 0.1` and `--y -0.1`. The results should agree to **a few mm** and **a few tenths of a degree**. Each run overwrites the previous values, so finish with the position you trust most, or average the results by hand in the YAML file.

If they disagree: the board isn't flat, isn't aligned with the car, or `--x`/`--y` was measured wrong.

## Step 3: vehicle and IMU values

Set these by hand in `runtime/vio/calibration.yaml`:

| Key | What | How |
|---|---|---|
| `wheelbase` | distance between the front and rear axles (m) | ruler |
| `steer_sign` | `1.0` if a **positive** steer command turns **left**, else `-1.0` | send a small positive steer from the dashboard and look |

Then check the IMU from a recorded drive:

1. Set `"RECORD": True` in `DEFAULT_CONFIG` ([vioConfig.py](../../src/algorithms/vio/vioConfig.py)), start `main.py`, and drive about 30 s in MANUAL with **clear left and right turns**.
2. Stop the program, set `RECORD` back to `False`, and run:

   ```bash
   python scripts/vioReplay.py runtime/vio_logs/<log folder> --calib-dt --write
   ```

   - A **negative correlation** means the IMU heading turns the wrong way: flip `imu_yaw_sign`.
   - With a strong correlation (≥ 0.5), `--write` saves `imu_time_offset`.

## Verify

1. **Scale:** start VIO, then push the car by hand along a **2 m** straight taped line. `VioPose.x` should read 2 m within 5 %, i.e. 1.9 to 2.1 m. A consistent error means the camera height or `--square` is wrong.
2. **Loop:** drive a closed loop and come back to the start. With a recorded log, `vioReplay.py` prints the start-to-end distance as a percentage of the distance travelled. Aim for under 5 %.

Commit `runtime/vio/calibration.yaml` once you are happy with it: it belongs to the car, and VIO reads it at start-up.
