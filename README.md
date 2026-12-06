# AirCursor

CS 396 ML & Sensing final project. Continuous cursor control with a smartwatch: wrist tilt moves the cursor, and one wrist gesture clicks.

Team: Victor Chen, Bo Wu, Sicheng Liu, Chih Yuan Tung, Shizhen Zhang

## Layout

- `proposal/v3/` final proposal (PDF and slides)
- `project/air_cursor_windows.py` / `project/air_cursor_mac.py` control the cursor continuously from calibrated tilt. The watch uses a fist-and-release click, and the phone prototype uses a double twist.
- `project/watch_data/` contains 20 original Wear OS recordings with five watch sensor channels per recording. `project/watch_source.py` reads these Sensor Logger CSVs and live HTTP Push data.
- `project/watch_click_model.py` trains the fist-and-release detector on labelled watch intervals. `project/click_model.py` trains the original phone model.
- `project/watch_motion_model.py` trains the steering axis model for `--watch-steering learned` from the labelled steering recordings.
- `project/save_recording.py` saves the current phyphox recording into `project/data/<name>/`
- `project/phyphox_stream.py` prints live accelerometer and gyroscope values from phyphox
- `project/sensorlogger_receiver.py` receives Sensor Logger HTTP push data (for testing Apple Watch streaming)
- `project/pilot/` pilot recordings (phone on the wrist, about 100 Hz, phyphox CSV export)
  - `A_flick` 10 single wrist flicks
  - `B_twist` 10 double wrist twists
  - `C_nonclick` about 70 s of everyday motion (cups, typing, raising the arm, waving)

## Dataset and ground truth

The dataset is in this repository: [`project/watch_data/`](project/watch_data/). It holds 20 Wear OS recordings made by our team with Sensor Logger in four sessions (one on November 26 and three on November 30, 2026). Each session has five recordings:

| Recording | Content | Ground truth |
|---|---|---|
| `Click_<n>` | repeated fist-and-release, 33 fists in total | release times in `project/watch_click_auto_labels.csv` |
| `Up_<n>`, `Down_<n>` | vertical steering, no intended clicks | vertical (from the folder name) |
| `Left_and_right_<n>` | horizontal steering, no intended clicks | horizontal (from the folder name) |
| `Up_and_down_<n>` | vertical steering, no intended clicks | vertical (from the folder name) |

The session number `<n>` is the same for all five recordings of a session, and the evaluations hold out whole sessions. Each folder has `WatchAccelerometer.csv` (linear acceleration), `WatchGyroscope.csv`, `WatchGravity.csv`, `WatchOrientation.csv` and `WatchTotalAcceleration.csv`, sampled at about 90–100 Hz. Every file has `time` (Unix time in nanoseconds), `seconds_elapsed` and the axis columns, `x, y, z` in m/s² or rad/s (`WatchOrientation.csv` holds a quaternion and yaw, pitch and roll).

`project/watch_click_auto_labels.csv` has one row per fist, with the columns `recording,start_s,end_s,group,source`: the recording folder, the close and release times in seconds from the start of the recording, the session, and `auto`. These labels come from the automatic pulse-pair rule in `project/watch_auto_labels.py`, not from video, and can be regenerated with `python project/watch_click_model.py --auto-label --save-labels project/watch_click_auto_labels.csv`. Steering recordings contain no intended clicks, so every click detected in them counts as a false click.

The release classifier is trained on a separate live capture, [`project/watch_trials/click-cued-12/`](project/watch_trials/README.md): 12 fist releases made on a timed cue. `release-labels.csv` gives, for each cue, the release time taken as the acceleration peak after the cue (inferred from the cue and the signal, not from video). Non-click windows come from the same capture and from the steering recordings of sessions 1–3 in `project/watch_data/`; session 4 is not used. `python project/train_watch_release.py` rebuilds exactly the bundled `project/models/watch_release_model.joblib`. Because its negatives include steering from sessions 1–3, the full-system replay in `eval_clicks.py` is not held out.

## Reproduce the report results

```sh
pip install -r requirements.txt
python project/watch_click_model.py --auto-label   # held-out pair classifier (leave one session out)
python project/eval_clicks.py                      # full system, 100 ms batches
python project/eval_clicks.py --batch 1.0          # full system, 1 s batches
python project/watch_motion_model.py               # steering axis model, held out by session
python project/train_watch_release.py              # rebuild the release classifier
```

| Report result | Command | Expected output |
|---|---|---|
| Table 1, held-out pair classifier | `watch_click_model.py --auto-label` | 14/33 fists, 0 false clicks over 14.5 minutes |
| Table 1, full system | `eval_clicks.py` | 16/33 fists, 1 false click in 15.2 min. Click_1 and Click_2 (firm fists): 14/18. Click_3 and Click_4 (light fists): 2/15 |
| Table 1, 1 s pushes | `eval_clicks.py --batch 1.0` | 1/33 fists, 0 false clicks |
| Table 2, steering | `watch_motion_model.py` | vertical share 14% → 53%, horizontal 99% → 98%, drift while clicking 1247 → 926 px, wrist flexion sign correct in 38 of 39 outward strokes |
| Release classifier (Model 2) | `train_watch_release.py` | 12 cue-labelled releases and 940 negatives; same coefficients as the bundled model |

`watch_click_model.py --auto-label` and `watch_motion_model.py` also save a retrained model in `project/`, which then overrides the bundled model in `project/models/`. So do `train_watch_release.py` (`project/watch_release_model.joblib`). Delete `project/watch_click_model.joblib`, `project/watch_motion_model.json` and `project/watch_release_model.joblib` afterwards to return to the bundled models before running `eval_clicks.py`.

## Wear OS watch

Install the Python dependencies in `requirements.txt`. Keep the Wear OS watch paired with the Android phone and open Sensor Logger on both devices. In the phone app, enable **Wrist Motion**, then configure [HTTP Push](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/PUSHING.md#http-push) for `http://<computer-LAN-IP>:8000/data`. The phone and computer need to be on the same local network. For responsive cursor control use a short push batch period, such as 100 ms if available.

```sh
python3 project/air_cursor_mac.py --sensor-logger
```

Start recording in Sensor Logger with your wrist resting comfortably. The default Mac mapping uses relative gyroscope movement at a fixed gain per direction. The same movement threshold applies in all four directions. A lower stop threshold lets you slow down for fine adjustments. The default gain favors precise aiming and may take several wrist strokes to cross the display. To reset your wrist without pulling the pointer back, pause briefly after the outward turn and then return. Changing direction without that pause moves the pointer in the new direction. Use `--watch-gain 0.7` for less movement or `--watch-gain 1.3` for more.

When click detection is enabled, a sharp jolt can briefly block movement from starting while the pointer is at rest. This reduces pointer movement from clasping or releasing the hand.

During a mostly horizontal or vertical stroke, the controller reduces smaller movements on the other axis. A deliberate diagonal still uses both axes at the normal gain.

`--watch-steering stroke` selects the older watch orientation mapping. `--watch-steering hybrid` uses bidirectional gyroscope movement with a gain that increases for quick turns. The optional `--watch-hold-assist` selects hybrid steering and adds movement while holding a turn of about 18° or more. `--watch-steering rotation` selects unbuffered relative steering. `--watch-steering continuous` keeps moving while holding a turn outside the dead zone.

`--watch-steering learned` uses the same trackpad with a trained steering model (see [Train the steering model](#train-the-steering-model)). For each wrist turn, the model chooses horizontal or vertical movement and moves the pointer only on that axis.

On Mac, `--watch-steering tilt` selects the previous tilt-to-speed mode, which is also the mode used by `project/air_cursor_windows.py`. In tilt mode, holding a tilt keeps the cursor moving, and returning the watch to level stops it. Its default dead zone is 4° and can be tuned with `--dead-zone`.

For custom tilt directions, add `--calibrate` and follow the neutral, right, left, up and down prompts. Set each pose, press Enter with your other hand, and hold until the countdown ends. AirCursor saves these poses in `project/watch_calibration.json`. Add `--saved` on later runs to reuse them.

Use short pushes such as 100 ms. The default queues timestamped gyroscope samples and updates the cursor between pushes. It drops old samples after a delayed burst. With one-second pushes, use tilt mode.

To check a recording, run the same controller with a recording folder and `--show`.

```sh
python3 project/air_cursor_mac.py --replay project/watch_data/Left_and_right_4-2026-11-30_04-49-20 --show
python3 project/air_cursor_mac.py --replay project/watch_data/Left_and_right_4-2026-11-30_04-49-20 --dry
```

`--dry` shows cursor movement without moving the pointer. Use `--watch-steering tilt` to show tilt velocities or `--saved` to replay with a saved tilt calibration. Watch replay uses `WatchGravity.csv`, `WatchAccelerometer.csv`, `WatchGyroscope.csv`, and `WatchOrientation.csv` when present.

### Test the watch with the target demo

Open the [target demo](project/demo_targets.html) in a browser on the computer. Launch AirCursor with `--sensor-logger` as above so it sends mouse events to the page. To click, leave any held travel pose, stop moving your wrist, then make and release a fist. In tilt or continuous mode, return to neutral before clicking. The page counts hits and misses. Press **R** to reset the demo score. Use `--print-click` when checking detections in the terminal.

### Train fist-and-release clicks

Use automatic labels for the current `watch_data` recordings.

```sh
python3 project/watch_click_model.py --auto-label --save-labels project/watch_click_auto_labels.csv
```

The script finds pairs of short linear acceleration bursts with opposing gyro motion and small wrist tilt. One burst of each pair must reach the 90th percentile of the acceleration envelope across all training `Click_` recordings. This threshold is saved in the model, so live detection compares each burst with the training data rather than with recent motion. Retrain after updating if AirCursor reports an older model. Candidate pairs in `Click_` recordings supply weak click labels. Similar pairs in steering and `Nonclick_` recordings supply non-click labels. The detector checks that both bursts stand out from nearby movement, waits for about 180 ms of sensor data after the candidate, and confirms the same release twice before clicking. The classifier trains on streaming observations. The trainer reports results by held-out recording round and uses several sampling offsets. Hit counts are relative to the exported automatic estimates.

Use `--print-click` for an on-watch check. Record everyday background motion in separate `Nonclick_` folders (for example, typing, walking, reaching for a cup, and adjusting the watch). Keep a separate recording for checking false clicks and record some intentional clicks with independently marked release times to measure missed clicks.

For independently timed clicks, make a CSV with the columns `recording,start_s,end_s,group`. Use the exact watch recording folder name and seconds from the beginning of the recording. Synchronized video or cue logs can mark the start of the fist and the end of the release. The optional `group` column identifies the participant. To assign a steering recording to a participant, add a row with its recording and group and empty time fields.

```sh
python3 project/watch_click_model.py --labels /path/to/fist-labels.csv
```

The independently timed mode trains on windows around the supplied releases, steering, and the period before each release. Name additional background recordings `Nonclick_...`. Both modes save `project/watch_click_model.joblib` for the watch controller.

The branch ships both trained Wear OS classifiers in `project/models/`. The release classifier uses cue-marked recordings and can trigger early on high-confidence releases. Both classifiers share a one-second cooldown. A model placed directly in `project/` overrides the corresponding bundled model, so retraining keeps local weights separate.

The [Wear OS live trials](project/watch_trials/README.md) include the raw packet capture, cue log, and derived labels used to train the release classifier. Run `python3 project/train_watch_release.py` from the repository root to rebuild it.

### Train the steering model

```sh
python3 project/watch_motion_model.py
```

The rule-based trackpad maps wrist roll to horizontal movement and wrist flexion to vertical movement. In the `Up_` and `Down_` recordings, the wrist mostly rolled and flexed only slightly, so replaying them through the trackpad moves the pointer mostly sideways. The steering model learns the axis from the recording labels instead. `Left_and_right_` recordings are horizontal. `Up_`, `Down_` and `Up_and_down_` recordings are vertical.

The model has two parts:

- A logistic regression reads the shape of the stroke so far and predicts the axis. Its features are each gyro axis's share of the rotation, how straight the stroke is on each axis, the stroke angle, and the peak rate.
- Horizontal strokes follow the main rotation direction of the `Left_and_right_` strokes. Vertical strokes move at the rotation speed along the stroke's own direction. The sign of the wrist flexion decides up or down.

The trainer runs a leave-one-round-out evaluation. It reports stroke accuracy, then replays every steering recording through the live trackpad in 100 ms batches with a model trained on the other rounds. For each recording it reports the share of pointer travel along the intended axis. It also replays the `Click_` recordings to report pointer drift while clicking, and counts how often the sign of wrist flexion matches the intended direction in the outward turns of the `Up_` and `Down_` recordings. It saves `project/watch_motion_model.joblib`. The bundled model is in `project/models/`.

## Setup guide: Mac + iPhone

These steps are for a **Mac** laptop with an **iPhone** strapped to the wrist (the phone stands in for the watch). On Windows, see [Running](#running) below.

### 1. Get the code (once)

1. Accept the GitHub invitation to this repository (the repo is private).
2. In VS Code press **Cmd+Shift+P**, type **Git: Clone**, choose **Clone from GitHub**, sign in to GitHub, pick `bowu2026-cpu/AirCursor`, and choose a folder. Open the cloned folder.
   If VS Code says git is missing, accept the prompt to install the Xcode command line tools.

### 2. Install Python packages (once)

Open the terminal in VS Code (**Terminal → New Terminal**) and run, one line at a time:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 project/click_model.py
```

- After `source .venv/bin/activate` the prompt starts with `(.venv)`. Run that line again in every new terminal.
- The last line retrains the click model on the Mac (a few minutes, ends with `Model trained ...`). It is needed because the macOS Python (3.9) gets an older scikit-learn that cannot read the model saved on Windows. Do not commit this retrained `click_model.joblib`.
- A yellow `NotOpenSSLWarning` is harmless.

### 3. Allow VS Code to control the mouse (once)

**System Settings → Privacy & Security → Accessibility**, turn on **Visual Studio Code** (add it with **+** if it is not listed). Then quit VS Code completely (**Cmd+Q**) and open it again. Without this the program runs but the cursor does not move.

### 4. Set up phyphox on the iPhone (once)

1. Install **phyphox** (free, RWTH Aachen University) from the App Store.
2. Make an experiment that records both sensors:
   - On the phyphox start screen tap **+** (top right) → **Add simple experiment** (Chinese UI: 添加简单实验).
   - Name it `IMU`, set the rate to **100 Hz**, tick **Accelerometer** and **Gyroscope**, tap **OK**.
   - `IMU` now appears at the top of the experiment list. Always use this one.
3. Phone settings: **Settings → Display & Brightness → Auto-Lock → Never**, and turn off **Low Power Mode** (it forces Auto-Lock back to 30 s).

### 5. Connect the iPhone to the Mac (every session)

1. Put the iPhone and the Mac on the **same network**. The most reliable option is the iPhone's **Personal Hotspot** with the Mac joined to it. School Wi-Fi (eduroam) often blocks device-to-device traffic.
2. In phyphox open `IMU`, tap **⋮** (top right) → **Allow remote access** (允许远程访问). The address appears at the bottom of the screen, for example `http://172.20.10.1` (hotspot) or `http://10.0.0.213` (Wi-Fi). On the iPhone there is no port number.
3. Keep phyphox open in the foreground with the screen on. If the screen locks or you switch apps, the connection stops.
4. Optional check: open the address in a browser on the Mac. You should see live graphs that move when you move the phone.

### 6. Strap on the phone

On the forearm next to the wrist, screen facing out, top toward the fingers, held firmly (a strap or rubber bands, not a glove, which slips).

### 7. Run

```
source .venv/bin/activate
python3 project/air_cursor_mac.py http://<address shown in phyphox>
```

1. The first time, do **not** add `--saved`. Press Enter and follow the calibration: hold still, twist the forearm **right**, **left**, point the forearm **up**, **down** (hold each about 2 s).
2. Open `project/demo_targets.html` in a browser (in VS Code: right-click it → **Reveal in Finder**, then double-click).
3. Tilt to move the cursor onto a target, return to neutral to stop, then **twist the wrist twice quickly** (like turning a door handle back and forth) to click.
4. Stop with **Ctrl+C** in the terminal. Next time add `--saved` to skip the calibration.

### 8. Updates

Run `git pull` in the VS Code terminal to get the latest code.

### Troubleshooting

| What you see | Fix |
|---|---|
| `No module named ...` | `source .venv/bin/activate`, then `pip install -r requirements.txt` |
| Cursor does not move at all | Accessibility permission (step 3), then restart VS Code |
| Status line shows `NO DATA` | phyphox not in the foreground, screen locked, or a different network |
| Connection refused / timed out | Check the address in phyphox; open it in the Mac's browser to test |
| Error loading `click_model.joblib` | Run `python3 project/click_model.py` once on this Mac |

## Running

Until the watch app works, a phone running phyphox stands in for the watch.

1. `pip install -r requirements.txt`
2. In phyphox, open a simple experiment with Accelerometer and Gyroscope, enable remote access, and keep the screen on. The laptop must be on the same network as the phone.
3. Check the stream: `python project/phyphox_stream.py http://<address shown in phyphox>`
4. Control the cursor: `python project/air_cursor_windows.py http://<address>` (on a Mac: `python3 project/air_cursor_mac.py http://<address>`) and follow the calibration prompts. Stop with Ctrl+C.
   - Calibration: hold still, then tilt right, left, up and down and hold each. The program learns the directions from this, so any phone placement works. The result is saved to `project/calibration.json`.
   - `--saved` reuses the last calibration
   - `--show` prints tilt angles only
   - `--replay project/pilot/B_twist` plays a recording back with the saved calibration (demo backup)
   - `--dry` computes speeds without moving the mouse
   - `--print-click` shows detected clicks without clicking; `--no-click` turns clicking off

## Click data

Record with phyphox, then save with `python project/save_recording.py <name>`:
- `B_<person>_<n>`: double wrist twists (about 5 s apart), moving the cursor normally in between
- `C_<person>_<n>`: everyday motion without clicking (steering, cups, typing, raising the arm, waving)

Then `python project/click_model.py` retrains on everything in `project/pilot/` and `project/data/` and prints cross-validated results.

Phone placement: on the forearm next to the wrist, screen facing out, top toward the fingers. Left/right comes from twisting the forearm, up/down from tilting the whole forearm at the elbow.
