# AGENTS.md — BFMC Brain (Raspberry Pi side)

Python multiprocess app that drives the BFMC car. It talks to a NUCLEO board over serial, reads a Pi camera, talks to the LocSys traffic server, and serves an Angular dashboard.

## Run / verify
- Setup: `bash setup.cmd` (venv, deps, `git submodule update --init`, frontend `npm ci`). Copy `.env.example` to `.env` and set `TRAFFIC_DEVICE_TOKEN`.
- Run: `python main.py` on the Pi, or `python main.py --dev` on a PC (uses `sim/serial` and `sim/picamera2` in place of the hardware). Docker: `docker compose up --build` (backend 5005, frontend 4200).
- **Run from the repo root.** Several paths are relative to the working directory: `src/utils/table_state.json` (threadWrite), `runtime/recordings`, `runtime/calibration/templates`, `calibration/source/drivers`.
- `src/data` is a git submodule (`ECC-BFMC/Shared`, branch `data`). It provides `TrafficCommunication`. If it is empty, `main.py` fails on import.
- CI (`.github/workflows/ci.yml`): `ruff check .` (errors only: E9/F63/F7/F82), `python -m compileall`, `pytest` (from the repo root, `tests/`), `pip-audit`, and `npm run build` in `src/dashboard/frontend`.

## Architecture
```
main.py ── creates queueList {Critical, Warning, General, Config, Log}
  ├─ processGateway (threadGateway)   message router (pub/sub)
  ├─ processDashboard                 Flask-SocketIO :5005 <-> Angular :4200
  ├─ processCamera (threadCamera)     picamera2 -> shared memory + notifications
  ├─ processSerialHandler (threadRead, threadWrite) <-> NUCLEO /dev/ttyACM*
  └─ processTrafficCommunication      (submodule) LocSys -> Location
```
- **Templates** (`src/templates/`): `WorkerProcess` runs `_init_threads()` in the child, starts the threads, sets `ready_event`, then loops `state_change_handler()` + `process_work()` every 0.1 s until `stop()`. `ThreadWithStop` loops `state_change_handler()` + `thread_work()` with `pause` seconds between iterations, and supports `pause()`/`resume()`/`stop()`.
- **Startup order**: main waits for every `ready_event`, then calls `StateMachine.initialize_starting_mode()`, which broadcasts `StateChange=DEFAULT`. On Ctrl+C, `stop()` is called on each process in reverse order, then `shutdown_process` (join → terminate → kill).

## Messaging (most changes touch this)
- Every message is an Enum in `src/utils/messages/allMessages.py` with `Queue`, `Owner`, `msgID`, `msgType`. **The routing key is the pair (`Owner` string, `msgID`)**, not the class name. That pair must be unique.
- `messageHandlerSender(queueList, Msg).send(v)` puts the value on `queueList[Msg.Queue]`. The gateway drains Critical > Warning > General and fans each message out to the subscriber pipes. `hasSubscribers()` reports the live subscriber count back from the gateway. Producers use it to skip work nobody reads (the camera produces nothing without subscribers).
- `messageHandlerSubscriber(queueList, Msg, "fifo"|"lastOnly", subscribe=True)`: `receive()` is non-blocking and returns `None` when empty. `lastOnly` drops older values. A type mismatch with `msgType` only logs a warning.
- **Gotcha:** the gateway keys subscribers by the *class name of the caller* (`__main__` at module level). A second subscriber from the same class to the same message is silently ignored and its pipe never receives anything.
- Subscribers and senders created in a process's `__init__` live in the parent and are pickled into the child. Threads are created in the child (`_init_threads`).
- `Log` queue: every process mirrors stdout/stderr into it. The dashboard streams it as `console_log`. Log files: `runtime/temp/{info,error}_<ts>.log`, last 3 runs kept. `logger.info(..., extra={"file_only": True})` keeps a record off the console and dashboard.

### Ripple effects of editing `allMessages.py`
- **The dashboard auto-wires every message.** `processDashboard.get_name_and_vals()` reflects over the module. It subscribes (`lastOnly`) to every message whose `Owner != "Dashboard"` (except `mainCamera`) and emits it on a Socket.IO event **named after the class**. For every `Owner == "Dashboard"` message it creates a sender that forwards frontend `{"Name": <ClassName>, "Value": ...}`.
- So renaming a class breaks the frontend event names (`web-socket.service.ts`, `table.component.ts`). Changing `Owner` or `msgID` breaks every existing subscriber. A new non-Dashboard message appears automatically in the dashboard; events not listed in `handledEvents` are shown by the table component.
- The dashboard subscribes to `serialCamera`, so the low-res camera stream is always produced while the dashboard runs.

## Components
- **Gateway** (`src/gateway`): handles `Config` messages (subscribe / unsubscribe / senderFeedback) before data. Dead pipes are pruned. An exception here stops all routing, so keep it defensive.
- **State machine** (`src/statemachine`): modes are DEFAULT, AUTO, MANUAL, LEGACY, STOP (`systemMode.py`, a per-component config dict). Transitions are in `transitionTable.py`; actions are `dashboard_<mode>_button`. Shared state uses a `multiprocessing.Manager` created in main **before** any process. `request_mode()` validates the transition and sends `StateChange` (Critical queue, mode name string). Who reacts:
  - main.py starts/stops TrafficCommunication from `traffic_com.process.enabled`.
  - processCamera pauses/resumes its threads from `camera.process.enabled`.
  - processSerialHandler does the same from `serial_handler.process.enabled`, and resumes only if serial is connected.
  - threadCamera only logs `camera.thread.resolution` and does not apply it.
  - Adding a mode requires entries in both `SystemMode` and `_TRANSITIONS`, plus the keys that consumers index (`camera`, `serial_handler`, `traffic_com`).
- **Camera** (`src/hardware/camera`): main stream 2048x1080 RGB, lores stream 512x270 (YUV→BGR). Frames go into shared-memory rings (`src/utils/sharedFrameBuffer.py`, names `bfmc_camera_main` / `bfmc_camera_lores`). The `mainCamera`/`serialCamera` messages carry only `{"seq", "timestamp", "shm", "shape"}`. Consumers read pixels with `NotifiedFrameReader`. `Record` toggles XVID recording to `runtime/recordings/`. Brightness and Contrast are applied once per second.
- **Serial** (`src/hardware/serialhandler`):
  - Protocol: `#<action>:<v1>;<v2>;;\r\n` built by `MessageConverter`. Arguments must be ints within the digit limits in `commands`.
  - NUCLEO replies are parsed in `threadRead.send_queue` (`@action:value;;`). Battery percentage = (mV − 7000) / 14.
  - `threadWrite` gates on KL: `Klem` "30" enables motors and sensors, "15" sensors only, "0" off. Speed, steer, brake, `Control` (vcd) and `ControlCalib` are forwarded only when KL = 30. On KL 15/30 it re-sends the sensor toggles from `table_state.json`. At startup it sends `batteryCapacity` from `table_state.json["init"]`. `stop()` sends KL 0.
  - A read/write error sends `SerialConnectionState=False`. The process then pauses its threads and retries the connection every 1 s.
  - **Editing a command or reply format requires a matching NUCLEO firmware change and an update to `sim/serial`** (used by `--dev` and the tests).
- **Dashboard backend** (`src/dashboard/processDashboard.py`):
  - One controlling browser session at a time, with a heartbeat. A `DrivingMode` message calls `request_mode`.
  - REST endpoints under `/api/*` cover wifi, table, calibration measurements, serial status, update and firmware.
  - Components:
    - `calibration.py`: drives runs through `ControlCalib`, fits splines, and writes C++ into templates under `runtime/calibration/templates`.
    - `wifi.py`: nmcli/Polkit, coordinated with `services/rpi-wifi-fallback` through a lock file.
    - `updates.py`: git self-update of this repo; its config is the `brain` section of `runtime/config.yaml`.
    - `firmware.py`: downloads the NUCLEO .bin from GitHub and copies it to the board's mass-storage mount.
    - `resourceProfiler.py`: records Pi CPU/RAM (1 s, psutil) and NUCLEO heap/stack (`ResourceMonitor`, every 5 s) while the mode is AUTO, and computes peak/average/median when AUTO is left. The dashboard polls `get_mode()` every 1 s and also checks right after a `DrivingMode` request. Stopping the app during AUTO also finishes and saves the run (`endMode` `SHUTDOWN`). Runs are saved to `runtime/resource_profiles/*.json` (git-ignored) and exposed as `resource_profile_status`/`resource_profile_result` events and `GET /api/resource-profile`. Stack is the firmware's high watermark. NUCLEO CPU is not reported.
  - Tokens are stored in `runtime/update_keys/`. That directory and `runtime/config.yaml` are git-ignored; never commit them.
- **Lane keeping** (`src/algorithms/laneKeeping`): active only in modes with `lane_keeping.thread.enabled` (AUTO). Reads `serialCamera` frames, runs `laneDetector.detectLane` (white lines in a horizontal band, lane centre vs image centre), then a PID. Sends `SteerMotor`/`SpeedMotor` (needs KL 30) and the pixel error on `LaneKeeping`. Sends speed 0 when the mode is left or after `MAX_MISSED_FRAMES` without a lane. Tunables are in `DEFAULT_CONFIG`.
- **Frontend** (`src/dashboard/frontend`, Angular 18): connects to `http://<host>:5005`. `dist/` is committed build output; `ng serve` does not use it.
- **services/**: systemd installers for the Pi (brain autostart on dashboard access, Angular autostart, Wi-Fi fallback hotspot). Installed copies live in `/opt` and `/etc`, so editing the repo does not change them until you re-run `install.sh`.

## Adding a component
- `scripts/newComponent.py` scaffolds `src/<category>/<name>/process<name>.py` + `threads/thread<name>.py`. **Bug:** it inserts *unindented* lines into `main.py` (IndentationError) and does not add the ready event to `allEvents`. Fix the indentation by hand after running it.
- Manual pattern: subclass `WorkerProcess` and `ThreadWithStop`, and add the messages to `allMessages.py`.
  - Construct the process inside the main.py `# ------ New component ... ------#` markers, append it to `allProcesses`, and append its `Event` to `allEvents`.
  - To react to modes, subscribe to `StateChange` and add the component's key to every `SystemMode` entry.
  - To read camera frames, subscribe to `serialCamera`/`mainCamera` and use `NotifiedFrameReader`.
  - To drive the car, send `SpeedMotor`/`SteerMotor` as an int string (speed mm/s in ±500, steer in deci-degrees ±250), with KL 30 active.
