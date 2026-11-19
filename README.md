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
