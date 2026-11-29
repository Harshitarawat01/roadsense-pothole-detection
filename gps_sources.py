# Where the vehicle's position comes from. Each source has position(t) -> (lat, lon),
# where t is seconds since the start of the run.

import csv
import config
from geo_utils import valid_latlon, parse_latlon

class RouteGPS:
    """Coordinates you recorded by hand, tied to video time.
    The car is assumed to move in a straight line between two rows."""

    def __init__(self, path=None):
        path = path or config.ROUTE_FILE
        if not path.exists():
            raise FileNotFoundError(f"GPS route file not found: {path}")
        with open(path, newline="", encoding="utf-8") as f:
            lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        self.points = []
        for row in csv.DictReader(lines):
            try:
                t = float(row["t_sec"])
                lat, lon = float(row["latitude"]), float(row["longitude"])
            except (KeyError, ValueError):
                raise ValueError(f"Bad row in {path.name}: {row}. "
                                 "Columns must be t_sec, latitude, longitude")
            if not valid_latlon(lat, lon):
                raise ValueError(f"Latitude/longitude out of range in {path.name}: {row}")
            self.points.append((t, lat, lon))
        if not self.points:
            raise ValueError(f"{path.name} has no coordinates in it")
        self.points.sort()

    def position(self, t):
        pts = self.points
        if t <= pts[0][0]:
            return pts[0][1], pts[0][2]
        if t >= pts[-1][0]:
            return pts[-1][1], pts[-1][2]
        for (t1, la1, lo1), (t2, la2, lo2) in zip(pts, pts[1:]):
            if t1 <= t <= t2:
                f = (t - t1) / (t2 - t1) if t2 > t1 else 0
                return la1 + f * (la2 - la1), lo1 + f * (lo2 - lo1)

class FixedGPS:
    def __init__(self, lat, lon):
        self.pos = (lat, lon)

    def position(self, t):
        return self.pos

def make_gps(spec):
    """--gps route | 28.6139,77.2090"""
    spec = (spec or "route").strip()
    if spec == "route":
        return RouteGPS()
    pair = parse_latlon(spec)
    if pair:
        return FixedGPS(*pair)
    raise ValueError("--gps must be 'route' or 'lat,lon' (for example 28.6139,77.2090)")
