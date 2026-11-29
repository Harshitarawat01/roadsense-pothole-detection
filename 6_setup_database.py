#  RoadSense - Step 6: create the MySQL database
#  python 6_setup_database.py            create database + table
#  python 6_setup_database.py --seed     ...and add a few demo potholes
#  python 6_setup_database.py --reset    wipe the table and start clean
 
import argparse
import sys
import config
import db_helper as db
from gps_sources import RouteGPS

def demo_centre():
    # put the demo potholes near the first point of your GPS route
    try:
        _, lat, lon = RouteGPS().points[0]
        return lat, lon
    except Exception:
        return 28.6139, 77.2090


def seed():
    lat, lon = demo_centre()
    # (north, east) offsets in degrees - roughly 20-60 m apart
    demo = [(0.0000, 0.0000, "Large"), (0.0003, 0.0002, "Medium"), (0.0006, -0.0002, "Small"),
            (-0.0004, 0.0004, "Medium"), (0.0002, -0.0005, "Large"), (-0.0003, -0.0003, "Small")]
    added = 0
    for dn, de, sev in demo:
        _, is_new = db.save_pothole(lat + dn, lon + de, sev, 0.80, source="seed")
        added += is_new
    print(f"Added {added} demo potholes around {lat:.5f}, {lon:.5f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop the potholes table first")
    ap.add_argument("--seed", action="store_true", help="add a few demo potholes")
    args = ap.parse_args()

    try:
        db.init_db(reset=args.reset)
    except Exception as e:
        print(f"Could not set up the database: {e}\n")
        print(f"  host={config.DB_HOST}:{config.DB_PORT}  user={config.DB_USER}")
        print("  - Is MySQL running? (start it from XAMPP / MySQL Workbench / Services)")
        print("  - Wrong password? Edit DB_PASSWORD in config.py or set ROADSENSE_DB_PASSWORD")
        sys.exit(1)

    print(f"Database '{config.DB_NAME}' is ready" + (" (table reset)" if args.reset else ""))
    if args.seed:
        seed()
    print(f"Active potholes right now: {len(db.get_active_potholes())}")


if __name__ == "__main__":
    main()
