#  RoadSense - Step 7: live detection + GPS + database
#  python 7_live_detect.py                         sample video + recorded route (gps_route.csv)
#  python 7_live_detect.py --source 0              laptop webcam
#  python 7_live_detect.py --source my_clip.mp4    your own video
#  python 7_live_detect.py --gps 28.6139,77.2090   one fixed position (desk test)
#  Keys:  Q quit    P pause

import argparse
import sys
import time
import cv2
import config
import db_helper as db
from detector import (load_model, detect, draw_detections, draw_banner, save_evidence, SEV_COLORS, AMBER, RED)
from geo_utils import haversine_m, feet_to_m
from gps_sources import make_gps
from tracker import PotholeTracker

SEV_RANK = {"Small": 1, "Medium": 2, "Large": 3}

def parse_args():
    ap = argparse.ArgumentParser(description="RoadSense live pothole detection")
    ap.add_argument("--source", default=str(config.BASE_DIR / "Dataset" / "sample_video.mp4"),
                    help="video file, or 0 for the webcam")
    ap.add_argument("--gps", default="route", help="route | live | lat,lon")
    ap.add_argument("--conf", type=float, default=None,
                    help="route | lat,lon")
    ap.add_argument("--skip", type=int, default=config.SKIP_FRAMES,
                    help="run the model on every Nth frame")
    ap.add_argument("--no-window", action="store_true", help="don't open a video window")
    return ap.parse_args()

def log_track(track, stats, known):
    """A pothole just went out of view - save it (unless it's a duplicate)."""
    det = track.best_det
    if track.best_pos is None:
        stats["no_gps"] += 1
        print(f"  {det['severity']} pothole seen but there was no GPS fix, not saved")
        return
    lat, lon = track.best_pos
    pid, is_new = db.save_pothole(lat, lon, det["severity"], det["confidence"], "dashcam")
    if is_new:
        db.set_image_path(pid, save_evidence(track.best_frame, [det], f"dashcam_{pid}.jpg"))
        known.append(db.get_pothole(pid))
        stats["new"] += 1
        print(f"  NEW pothole #{pid}: {det['severity']} at {lat:.6f}, {lon:.6f}")
    else:
        stats["duplicate"] += 1
        print(f"  duplicate of pothole #{pid}, not saved again")


def make_zones(potholes):
    return {p["id"]: {"lat": p["latitude"], "lon": p["longitude"], "inside": False, "seen": False}
            for p in potholes}


def update_zones(zones, pos, saw_pothole, enter_m):
    """Tracks the vehicle driving past each saved pothole.
    Returns the ids of the ones it has just driven away from."""
    left = []
    if pos is None:
        return left
    exit_m = enter_m * 1.5        # a bit of slack so GPS jitter doesn't split one pass in two
    for pid, z in zones.items():
        d = haversine_m(pos[0], pos[1], z["lat"], z["lon"])
        if d <= enter_m:
            z["inside"] = True
            if saw_pothole:
                z["seen"] = True
        elif z["inside"] and d > exit_m:
            z["inside"] = False
            left.append(pid)
    return left

def finish_pass(pid, zones, known, stats):
    z = zones[pid]
    if z["seen"]:
        db.reset_clean_passes(pid)
        print(f"  passed pothole #{pid}: still there, clean-pass count back to 0")
    else:
        count, repaired = db.mark_clean_pass(pid)
        stats["clean_passes"] += 1
        if repaired:
            stats["repaired"] += 1
            print(f"  pothole #{pid}: {count} clean passes in a row -> marked REPAIRED")
            known[:] = [k for k in known if k["id"] != pid]
            del zones[pid]
            return
        print(f"  passed pothole #{pid}: nothing detected ({count}/{config.CLEAN_PASSES_NEEDED})")
    z["seen"] = False

def nearest_known(known, pos):
    if pos is None:
        return None
    best = None
    for p in known:
        d = haversine_m(pos[0], pos[1], p["latitude"], p["longitude"])
        if best is None or d < best[1]:
            best = (p, d)
    return best

def draw_alerts(frame, detections, nearest):
    row = 0
    if detections:
        worst = max(detections, key=lambda d: (SEV_RANK[d["severity"]], d["area"]))
        sev = worst["severity"]
        draw_banner(frame, f"POTHOLE AHEAD - {sev.upper()}", SEV_COLORS[sev], row)
        row += 1
    if nearest and nearest[1] <= config.ALERT_AMBER_M:
        p, d = nearest
        color = RED if d <= config.ALERT_RED_M else AMBER
        draw_banner(frame, f"Known pothole {d:.0f} m away ({p['severity']})", color, row)

def draw_hud(frame, pos, gps, n_known):
    if pos is None:
        why = getattr(gps, "last_problem", "") or "no fix"
        text = f"GPS: {why}"
    else:
        text = f"GPS: {pos[0]:.5f}, {pos[1]:.5f}"
    text += f"   |   {n_known} active potholes in database   |   Q quit  P pause"
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 28), (frame.shape[1], h), (30, 30, 30), -1)
    cv2.putText(frame, text, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

def main():
    args = parse_args()

    try:
        gps = make_gps(args.gps)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"GPS setup problem: {e}")
    try:
        db.ping()
    except Exception as e:
        sys.exit(f"Can't reach the database: {e}\nRun 6_setup_database.py first and check config.py")
    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {args.source}")
    try:
        model = load_model()
    except FileNotFoundError as e:
        sys.exit(str(e))
    is_file = source != 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0

    known = db.get_active_potholes()
    zones = make_zones(known)
    enter_m = feet_to_m(config.CHECK_RADIUS_FT)
    tracker = PotholeTracker()
    stats = {"new": 0, "duplicate": 0, "no_gps": 0, "clean_passes": 0, "repaired": 0}

    print(f"Source: {args.source}\nGPS: {args.gps}   |   {len(known)} active potholes already in the database")
    print("Running... (Q in the video window, or Ctrl+C, to stop)\n")

    start = time.time()
    frame_num = 0
    detections = []
    paused = False
    natural_end = False

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    natural_end = is_file
                    break
                frame_num += 1
                t = frame_num / fps if is_file else time.time() - start
                pos = gps.position(t)

                if frame_num % args.skip == 0:
                    detections = detect(model, frame, args.conf)
                    for tr in tracker.update(detections, pos, frame):
                        log_track(tr, stats, known)

                for pid in update_zones(zones, pos, bool(detections), enter_m):
                    finish_pass(pid, zones, known, stats)

                if args.no_window:
                    if total and frame_num % 100 == 0:
                        print(f"  ...frame {frame_num}/{total}")
                    continue

                shown = frame.copy()
                draw_detections(shown, detections)
                draw_alerts(shown, detections, nearest_known(known, pos))
                draw_hud(shown, pos, gps, len(known))

            if not args.no_window:
                cv2.imshow("RoadSense - live detection", shown)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    paused = not paused
    except KeyboardInterrupt:
        print("\nStopped.")

    for tr in tracker.flush():
        log_track(tr, stats, known)
    if natural_end:
        # the video ended while still near a saved pothole: count that as a finished pass
        for pid in [p for p, z in zones.items() if z["inside"]]:
            finish_pass(pid, zones, known, stats)

    cap.release()
    if not args.no_window:
        cv2.destroyAllWindows()

    print("\n--- run summary ---")
    print(f"frames read : {frame_num}")
    print(f"new potholes saved : {stats['new']}")
    print(f"duplicates skipped : {stats['duplicate']}")
    print(f"seen without GPS fix : {stats['no_gps']}")
    print(f"clean passes counted : {stats['clean_passes']}")
    print(f"marked repaired : {stats['repaired']}")


if __name__ == "__main__":
    main()
