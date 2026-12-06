# Wear OS live trials

These six captures were made while testing Sensor Logger HTTP Push on a Mac.

| Folder | Recorded activity | Timing record |
| --- | --- | --- |
| `click-cued-12` | 12 cued fist releases and a background movement period | `events.jsonl` |
| `click-free-4` | Four fist attempts reported after the trial | No per-attempt timestamps |
| `click-cued-6-retest` | Six cued fist attempts with the watch kept awake | `cues.jsonl` |
| `click-cued-6-interrupted` | Six cued fist attempts with a gap in the watch stream | `cues.jsonl` |
| `translation-four-directions-partial` | Four-direction translation run stopped after the ninth prompt | `test.jsonl` |
| `translation-four-directions-retest` | Complete 12-prompt translation run | `test.jsonl` |

Each `watch.jsonl` row records one received packet. `arrival` is the Mac's time in nanoseconds. `rows` contains the watch sensor names, capture timestamps in nanoseconds, readings, and sensor accuracy fields. The timing files contain cues and test events recorded on the Mac. Cues mark when the instruction was presented. The translation logs also contain the cursor motion estimated by the test.

The bundled release classifier uses the `click-cued-12` capture. `release-labels.csv` lists the selected acceleration peak for each release cue. Both time columns are in seconds from the start of the cue log after aligning the two clocks. The labels are inferred from the cue and the sensor signal. The trainer also uses non-click windows from the same capture and the earlier direction recordings under `project/watch_data/`, reserving the fourth recording round.

Install the dependencies from `requirements.txt` and run the following command from the repository root.

```sh
python3 project/train_watch_release.py
```

This writes `project/watch_release_model.joblib`, which AirCursor loads in preference to the bundled model. Use `--save-labels /path/to/labels.csv` to regenerate the label table.
