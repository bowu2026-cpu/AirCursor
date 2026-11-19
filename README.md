# AirCursor

CS 396 ML & Sensing final project. Continuous cursor control with a smartwatch: wrist tilt moves the cursor, and one wrist gesture clicks.

Team: Victor Chen, Bo Wu, Sicheng Liu, Chih Yuan Tung, Shizhen Zhang

## Layout

- `proposal/v3/` final proposal (PDF and slides)
- `project/air_cursor.py` Part 2 prototype: tilt to cursor velocity (calibration, dead zone, smoothing, speed cap)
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
4. Control the cursor: `python project/air_cursor.py http://<address>` and follow the calibration prompts. Stop with Ctrl+C.
   - Calibration: hold still, then tilt right, left, up and down and hold each. The program learns the directions from this, so any phone placement works. The result is saved to `project/calibration.json`.
   - `--saved` reuses the last calibration
   - `--show` prints tilt angles only
   - `--replay project/pilot/B_twist/Accelerometer.csv` plays a recording back with the saved calibration (demo backup)
   - `--dry` computes speeds without moving the mouse

Phone placement: on the forearm next to the wrist, screen facing out, top toward the fingers. Left/right comes from twisting the forearm, up/down from tilting the whole forearm at the elbow.
