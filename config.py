# RoadSense - settings shared by the scripts and the Streamlit app

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# MySQL. Edit these, or set the ROADSENSE_DB_* environment variables so the
# password doesn't end up on GitHub.
DB_HOST     = os.getenv("ROADSENSE_DB_HOST", "localhost")
DB_PORT     = int(os.getenv("ROADSENSE_DB_PORT", "3306"))
DB_USER     = os.getenv("ROADSENSE_DB_USER", "root")
DB_PASSWORD = os.getenv("ROADSENSE_DB_PASSWORD", "")
DB_NAME     = os.getenv("ROADSENSE_DB_NAME", "roadsense")

# detection - same numbers as 4_predict_image.py / 5_predict_video.py
MODEL_PATH  = BASE_DIR / "model" / "best.pt"
CONF        = 0.40
IOU         = 0.50
SKIP_FRAMES = 2            # run the model on every 2nd frame

# severity is decided from the box area in pixels ( 
SMALL_MAX_AREA  = 10_000
MEDIUM_MAX_AREA = 30_000

# a pothole must show up in this many processed frames before it is saved,
# and the tracker forgets it after this many processed frames without a match
MIN_HITS   = 3
MAX_MISSED = 4

# duplicate check + repair verification
DUPLICATE_RADIUS_FT = 10   # a new detection this close to an Active pothole is not saved again
CHECK_RADIUS_FT     = 30   # vehicle has to get this close to a saved pothole for a pass to count
CLEAN_PASSES_NEEDED = 3    # clean passes in a row before a pothole is marked Repaired

# driver warning for potholes that are already in the database
ALERT_AMBER_M = 150
ALERT_RED_M   = 50

# where things live
ROUTE_FILE    = BASE_DIR / "gps_route.csv"
EVIDENCE_DIR  = BASE_DIR / "evidence"

# live phone GPS (gps_server.py): ignore a reading if it is older than this,
# Streamlit authority page. Not real security, it only keeps casual visitors out.
AUTHORITY_PASSWORD = os.getenv("ROADSENSE_AUTH_PASSWORD", "")
