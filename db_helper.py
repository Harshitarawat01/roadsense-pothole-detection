# every MySQL query in the project lives here. The detection script and the
# Streamlit app both just import this file and call the functions.

import mysql.connector
import config
from geo_utils import haversine_m, bounding_box, feet_to_m, valid_latlon

SEVERITIES = ("Small", "Medium", "Large")

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS potholes (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    latitude         DOUBLE NOT NULL,
    longitude        DOUBLE NOT NULL,
    severity         ENUM('Small','Medium','Large') NOT NULL,
    confidence       FLOAT NULL,
    status           ENUM('Active','Repaired') NOT NULL DEFAULT 'Active',
    clean_pass_count INT NOT NULL DEFAULT 0,
    source           VARCHAR(20) NOT NULL DEFAULT 'dashcam',
    image_path       VARCHAR(255) NULL,
    verified_by      VARCHAR(20) NULL,
    created_at       TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    repaired_at      TIMESTAMP NULL DEFAULT NULL,
    INDEX idx_status_location (status, latitude, longitude)
)
"""

def _connect(with_db=True):
    params = dict(host=config.DB_HOST, port=config.DB_PORT, user=config.DB_USER, password=config.DB_PASSWORD)
    if with_db:
        params["database"] = config.DB_NAME
    return mysql.connector.connect(**params)

def _query(sql, params=()):
    conn = _connect()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params)
        return cur.fetchall()
    finally:
        conn.close()

def _execute(sql, params=()):
    """Runs an INSERT/UPDATE. Returns (last insert id, rows changed)."""
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
        return cur.lastrowid, cur.rowcount
    finally:
        conn.close()

def init_db(reset=False):
    conn = _connect(with_db=False)
    try:
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{config.DB_NAME}`")
        cur.execute(f"USE `{config.DB_NAME}`")
        if reset:
            cur.execute("DROP TABLE IF EXISTS potholes")
        cur.execute(CREATE_TABLE)
        conn.commit()
    finally:
        conn.close()

def ping():
    """Raises if the database or the table isn't reachable."""
    _query("SELECT COUNT(*) AS n FROM potholes")

# reading  
def get_active_potholes():
    return _query("SELECT * FROM potholes WHERE status = 'Active' ORDER BY id")

def get_repaired_potholes(limit=50):
    return _query("SELECT * FROM potholes WHERE status = 'Repaired' "
                  "ORDER BY repaired_at DESC LIMIT %s", (limit,))

def get_pothole(pothole_id):
    rows = _query("SELECT * FROM potholes WHERE id = %s", (pothole_id,))
    return rows[0] if rows else None

def find_nearby_active(lat, lon, radius_ft=None):
    """Closest Active pothole within radius_ft of the point, as (row, distance_m), or None."""
    radius_m = feet_to_m(radius_ft if radius_ft is not None else config.DUPLICATE_RADIUS_FT)
    south, north, west, east = bounding_box(lat, lon, radius_m)
    rows = _query("SELECT * FROM potholes WHERE status = 'Active' "
                  "AND latitude BETWEEN %s AND %s AND longitude BETWEEN %s AND %s",
                  (south, north, west, east))
    best = None
    for r in rows:
        d = haversine_m(lat, lon, r["latitude"], r["longitude"])
        if d <= radius_m and (best is None or d < best[1]):
            best = (r, d)
    return best

def is_duplicate(lat, lon):
    return find_nearby_active(lat, lon) is not None

# writing 
def save_pothole(lat, lon, severity, confidence=None, source="dashcam", image_path=None):
    """Saves a pothole unless an Active one is already within the duplicate radius.
    Returns (pothole_id, is_new). For a duplicate, the id is the existing pothole's."""
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
    if not valid_latlon(lat, lon):
        raise ValueError(f"latitude/longitude out of range: {lat}, {lon}")
    hit = find_nearby_active(lat, lon)
    if hit:
        return hit[0]["id"], False
    new_id, _ = _execute(
        "INSERT INTO potholes (latitude, longitude, severity, confidence, source, image_path) "
        "VALUES (%s, %s, %s, %s, %s, %s)",
        (lat, lon, severity, confidence, source, image_path))
    return new_id, True

def set_image_path(pothole_id, image_path):
    _execute("UPDATE potholes SET image_path = %s WHERE id = %s", (image_path, pothole_id))

def mark_clean_pass(pothole_id):
    """The vehicle drove past and the model saw nothing. Adds one to the count and
    marks the pothole Repaired once it reaches CLEAN_PASSES_NEEDED.
    Returns (count, repaired_now)."""
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE potholes SET clean_pass_count = clean_pass_count + 1 "
                    "WHERE id = %s AND status = 'Active'", (pothole_id,))
        cur.execute("SELECT clean_pass_count FROM potholes WHERE id = %s", (pothole_id,))
        row = cur.fetchone()
        count = row[0] if row else 0
        repaired = False
        if cur.rowcount and count >= config.CLEAN_PASSES_NEEDED:
            cur.execute("UPDATE potholes SET status = 'Repaired', verified_by = 'Auto', "
                        "repaired_at = NOW() WHERE id = %s AND status = 'Active'", (pothole_id,))
            repaired = cur.rowcount > 0
        conn.commit()
        return count, repaired
    finally:
        conn.close()

def reset_clean_passes(pothole_id):
    """A pass where the pothole was still there - the 'in a row' count starts over."""
    _execute("UPDATE potholes SET clean_pass_count = 0 "
             "WHERE id = %s AND status = 'Active' AND clean_pass_count > 0", (pothole_id,))

def mark_repaired(pothole_id, by="Authority"):
    """Manual repair. Returns True if a pothole was actually changed."""
    _, changed = _execute("UPDATE potholes SET status = 'Repaired', verified_by = %s, "
                          "repaired_at = NOW() WHERE id = %s AND status = 'Active'",
                          (by, pothole_id))
    return changed > 0
