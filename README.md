# roadsense-pothole-detection/

Pothole detection, severity grading, GPS tagging and automatic repair verification from dashcam video.

RoadSense watches road video, finds potholes with a fine-tuned **YOLOv8s** model, grades each one as Small, Medium or Large, attaches a GPS position, and stores every unique pothole once in a **MySQL** database. A **Streamlit** web app shows the potholes on a map, lets people report new ones with a photo, and lets an authority mark potholes as repaired. If a vehicle drives past a saved pothole three times in a row and the model sees nothing there, the pothole is closed automatically.

## What it does

- **Detects potholes** in images, video files and webcam streams (YOLOv8s, one class).
- **Grades severity** (Small / Medium / Large) from the size of the bounding box.
- **Tracks potholes across frames** so one pothole in a video becomes one record, not dozens.
- **Tags each pothole with a location** using a GPS route file or a fixed coordinate.
- **Avoids duplicates**: a new pothole within 10 ft of an Active one is not saved again.
- **Warns the driver** on screen: amber within 150 m of a known pothole, red within 50 m.
- **Verifies repairs**: three clean drive-bys in a row mark a pothole as Repaired. An authority can also close one manually.
- **Web app** with a live map, a citizen report page (the photo is checked by the same model before it is saved) and a password-protected authority page.

## How it works

1. Every 2nd frame of the video goes through the YOLOv8s detector (confidence 0.40, IoU 0.50).
2. A box is converted to a severity label using its pixel area (under 10,000 px² is Small, under 30,000 is Medium, otherwise Large).
3. An IoU-based tracker links boxes across frames. A pothole must be seen in at least 3 processed frames to count, which removes one-frame false alarms.
4. When a track ends, the frame where the box was largest (the vehicle was closest) is used for the severity, and the vehicle's GPS position at that moment becomes the pothole's location.
5. Before saving, the database is checked for an Active pothole within 10 ft. A bounding-box filter in SQL narrows the candidates, then the haversine distance gives the exact answer.
6. On later drives, coming within 30 ft of a saved pothole and then leaving counts as one pass. If nothing was detected during the pass, the clean-pass counter goes up; otherwise it resets. At 3 the pothole becomes Repaired.

## Results

Fine-tuned from the pretrained `yolov8s.pt` weights for 20 epochs on 1,000 labelled pothole images (792 train / 208 validation), image size 640, batch size 8, on CPU.

| Metric (validation) | Value |
| --- | --- |
| Precision | 0.735 |
| Recall | 0.637 |
| mAP@50 | 0.728 |
| mAP@50-95 | 0.460 |

On a laptop CPU the model runs at roughly 6 FPS on processed frames, which is fine for offline processing but not real time.

> **Please read these numbers with care.** About 46% of the validation images turned out to be byte-identical copies of training images, so the metrics above are optimistic. The dataset also has no pothole-free images and no separate test split. Fixing this (de-duplicate, re-split, add a held-out test set) is the first item in the roadmap below. Also note that the video summary counts detections per frame, not distinct potholes. Distinct potholes are counted by the tracker in `7_live_detect.py`.

Training curves, confusion matrix, precision-recall curve and sample detections are in `output/graphs/` and `model/plots/`:

| | |
| --- | --- |
| ![Training curves](output/graphs/1_training_curves.png) | ![Sample detections](output/graphs/4_sample_detections.png) |
| ![Precision-recall curve](model/plots/BoxPR_curve.png) | ![Confusion matrix](model/plots/confusion_matrix.png) |

## Tech stack

Python · Ultralytics YOLOv8 (PyTorch) · OpenCV · NumPy · pandas · Matplotlib · MySQL (`mysql-connector-python`) · Streamlit · OpenStreetMap Nominatim (place-name search)

## Project structure

```
roadsense-pothole-detection/
├── 1_setup.py            install the Python packages
├── 2_train.py            fine-tune YOLOv8s, save weights and plots to model/
├── 3_evaluate.py         build evaluation graphs in output/graphs/
├── 4_predict_image.py    detect potholes in a single image
├── 5_predict_video.py    detect potholes in a video or webcam, save annotated output
├── 6_setup_database.py   create the MySQL database and table
├── 7_live_detect.py      full pipeline: detect, track, GPS, database, repair check
├── app.py                Streamlit web app
├── config.py             shared settings (thresholds, paths, database)
├── detector.py           model loading, detection, severity, drawing
├── tracker.py            IoU tracker (one pothole = one track)
├── geo_utils.py          haversine distance, bounding box, geocoding
├── gps_sources.py        GPS from a route CSV or a fixed point
├── db_helper.py          all database queries
├── data.yaml             dataset description for YOLO
├── gps_route.csv         sample route (time -> latitude/longitude)
├── requirements.txt
├── Dataset/
│   └── sample_video.mp4  15 s demo clip (1280x720, 25 fps)
├── model/
│   ├── best.pt           trained pothole detector
│   └── plots/            training log, confusion matrices, PR curve
└── output/graphs/        generated charts
```

The numbers in the script names are the order in which they are meant to be run. The reusable code lives in the unnumbered modules.

## Getting started

### Requirements

- Python 3.10 or newer
- MySQL 8 (running locally or reachable over the network)
- A webcam is optional

### Install

```bash
git clone https://github.com/Harshitarawat01/roadsense-pothole-detection.git
cd roadsense-pothole-detection
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### Configure the database

Settings are read from environment variables, so no passwords live in the code.

| Variable | Meaning | Default |
| --- | --- | --- |
| `ROADSENSE_DB_HOST` | MySQL host | `localhost` |
| `ROADSENSE_DB_PORT` | MySQL port | `3306` |
| `ROADSENSE_DB_USER` | MySQL user | `root` |
| `ROADSENSE_DB_PASSWORD` | MySQL password | none, you must set it |
| `ROADSENSE_DB_NAME` | Database name | `roadsense` |
| `ROADSENSE_AUTH_PASSWORD` | Password for the authority page | none, you must set it |

PowerShell example:

```powershell
$env:ROADSENSE_DB_PASSWORD = "your-mysql-password"
$env:ROADSENSE_AUTH_PASSWORD = "choose-a-password"
```

Create the database and table (add `--seed` for six demo potholes, `--reset` to drop the table):

```bash
python 6_setup_database.py --seed
```

### Run it

The trained model is included, so you can try the detector straight away.

```bash
# One image (a random validation image is used if --image is left out)
python 4_predict_image.py --image path/to/road.jpg

# A video file, or webcam with --video 0
python 5_predict_video.py --video Dataset/sample_video.mp4

# Full pipeline on the sample clip: detect, track, GPS, database, repair check
python 7_live_detect.py --source Dataset/sample_video.mp4 --gps route

# Web app
python -m streamlit run app.py
```

`7_live_detect.py` options: `--source` (video path or camera index), `--gps` (`route` or a fixed `lat,lon`), `--conf` (confidence threshold), `--skip` (process every Nth frame), `--no-window` (run without a preview window). Annotated pothole photos are saved to `evidence/`.

### Using your own GPS data

`gps_route.csv` maps a second of the video to a position:

```
t_sec,latitude,longitude,label
0,28.61390,77.20900,start
4,28.61405,77.20920,pothole 1
```

The coordinates that ship with the repo are **placeholders** (central Delhi) so the scripts run out of the box. Potholes saved from the sample clip therefore do not sit at real locations. Replace the file with a route recorded alongside your own video.

### Training your own model

Training needs the dataset, which is not stored in this repository because of its size. Download **Potholes Detection YOLOv8** by Angga DwiSunarto from [Kaggle](https://www.kaggle.com/datasets/anggadwisunarto/potholes-detection-yolov8) (licence: CC0 Public Domain) and place the `train/` and `valid/` folders inside `Dataset/`, like this:

```
Dataset/
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```


Then run:

```bash
python 2_train.py
python 3_evaluate.py
```

Training is set to `device="cpu"` and took about 13 hours on a laptop. Change it to `0` in `2_train.py` if you have an NVIDIA GPU. Ultralytics downloads `yolov8s.pt` automatically on the first run.

## Settings

Everything tunable lives in `config.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `CONF` / `IOU` | 0.40 / 0.50 | Detection confidence and NMS threshold |
| `SKIP_FRAMES` | 2 | Process every 2nd frame |
| `SMALL_MAX_AREA` / `MEDIUM_MAX_AREA` | 10,000 / 30,000 | Severity thresholds in px² (tuned for 1280x720) |
| `MIN_HITS` / `MAX_MISSED` | 3 / 4 | Frames needed to confirm a track / frames allowed to miss |
| `DUPLICATE_RADIUS_FT` | 10 | Duplicate radius |
| `CHECK_RADIUS_FT` | 30 | Radius of a repair-check pass |
| `CLEAN_PASSES_NEEDED` | 3 | Clean passes before auto-repair |
| `ALERT_AMBER_M` / `ALERT_RED_M` | 150 / 50 | Driver warning distances |

## Known limitations

- Severity comes from pixel area, so it depends on camera resolution and distance. It is not a measurement in centimetres.
- The saved location is the vehicle's GPS position, not the pothole's exact ground position. Consumer GPS error is similar in size to the 10 ft duplicate radius.
- Repair verification counts any detection inside the check zone, not specifically the saved pothole, and three missed detections can close a pothole by mistake.
- The model was trained on photographs from many cameras, mostly close-ups, and has never seen pothole-free roads. Expect false positives on patches, manhole covers, shadows and wet road in real dashcam footage.
- The tracking, GPS and database logic has been demonstrated end to end but not benchmarked against ground-truth data.
- The web app is a prototype: plain password check, no user accounts, no rate limiting.

## Roadmap

- [ ] Remove duplicate images, re-split the dataset, add pothole-free images and a held-out test set
- [ ] Train longer on a GPU and compare larger models
- [ ] Real-world severity using camera calibration or depth
- [ ] Repair check that matches the same pothole by location and appearance
- [ ] Live phone GPS input
- [ ] Unit tests, one shared severity function, proper logging
- [ ] Hashed passwords and user roles in the web app
- [ ] End-to-end evaluation on a route with surveyed pothole locations

## License

Released under the GNU Affero General Public License v3.0. See [LICENSE](LICENSE).
Built on Ultralytics YOLOv8 (AGPL-3.0). The training dataset is CC0.
