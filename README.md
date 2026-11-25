# AirCursor

CS 396 ML & Sensing final project. Continuous cursor control with a smartwatch: wrist tilt moves the cursor, and one wrist gesture clicks.

Team: Victor Chen, Bo Wu, Sicheng Liu, Chih Yuan Tung, Shizhen Zhang

## Layout

- `proposal/v3/` final proposal (PDF and slides)
- `project/air_cursor_windows.py` / `project/air_cursor_mac.py` tilt moves the cursor (calibration, dead zone, smoothing, speed cap); a double wrist twist clicks at the spot where the cursor was before the twist. The Mac version also scales the speed to the screen width and waits for macOS to apply the cursor move before clicking
- `project/click_model.py` Part 3: trains and evaluates the click classifier (random forest on 2.5 s windows), saves `click_model.joblib`
- `project/save_recording.py` saves the current phyphox recording into `project/data/<name>/`
- `project/phyphox_stream.py` prints live accelerometer and gyroscope values from phyphox
- `project/sensorlogger_receiver.py` receives Sensor Logger HTTP push data (for testing Apple Watch streaming)
- `project/pilot/` pilot recordings (phone on the wrist, about 100 Hz, phyphox CSV export)
  - `A_flick` 10 single wrist flicks
  - `B_twist` 10 double wrist twists
  - `C_nonclick` about 70 s of everyday motion (cups, typing, raising the arm, waving)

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

## User study

1. Start `air_cursor_mac.py` / `air_cursor_windows.py` as above and calibrate for the participant.
2. Open `project/study.html` in a browser and make it full screen. Enter an anonymous ID (`P01`, `P02`, ...), not a name.
3. Practice until the participant is comfortable, then the experimenter presses **Enter**. 20 trials follow: rest the cursor in the centre circle, a target appears in one of 8 directions (100/120/140 px), click it; a trial times out after 20 s. Then 60 s of following a moving dot without clicking.
4. The page downloads `aircursor_<ID>_<time>.csv`. Move it into `project/study_data/`. **Esc** stops a session early and still saves what was recorded.
5. `python project/analyze_study.py` prints Markdown tables (per participant, by target size, by direction, overall); `--out summary.csv` also saves the per-participant numbers.

For a quick test of the page: `study.html?trials=3&timeout=10&noclick=10`.

## Click data

Record with phyphox, then save with `python project/save_recording.py <name>`:
- `B_<person>_<n>`: double wrist twists (about 5 s apart), moving the cursor normally in between
- `C_<person>_<n>`: everyday motion without clicking (steering, cups, typing, raising the arm, waving)

Then `python project/click_model.py` retrains on everything in `project/pilot/` and `project/data/` and prints cross-validated results.

Phone placement: on the forearm next to the wrist, screen facing out, top toward the fingers. Left/right comes from twisting the forearm, up/down from tilting the whole forearm at the elbow.
