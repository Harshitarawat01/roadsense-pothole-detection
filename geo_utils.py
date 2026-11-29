# distance maths and location lookup

import math
import re

EARTH_RADIUS_M = 6_371_000
FEET_PER_METRE = 3.28084

def feet_to_m(feet):
    return feet / FEET_PER_METRE

def m_to_feet(metres):
    return metres * FEET_PER_METRE

def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between two lat/lon points along the earth's surface."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))

def bounding_box(lat, lon, radius_m):
    """(south, north, west, east) of a square around the point.
    Used to cut the database search down before the exact haversine check."""
    dlat = math.degrees(radius_m / EARTH_RADIUS_M)
    dlon = math.degrees(radius_m / (EARTH_RADIUS_M * max(math.cos(math.radians(lat)), 0.01)))
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon

def valid_latlon(lat, lon):
    return -90 <= lat <= 90 and -180 <= lon <= 180

def parse_latlon(text):
    """'28.6139, 77.2090' -> (28.6139, 77.209). Returns None if it isn't a coordinate pair."""
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$", text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    return (lat, lon) if valid_latlon(lat, lon) else None

def geocode(place):
    """Look a place name up on OpenStreetMap (Nominatim). Needs internet.
    Returns (lat, lon, display_name) or None."""
    import requests
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place, "format": "json", "limit": 1},
            headers={"User-Agent": "RoadSense"},
            timeout=8,
        )
        r.raise_for_status()
        hits = r.json()
    except Exception:
        return None
    if not hits:
        return None
    return float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0].get("display_name", place)

def resolve_location(text):
    """Accepts 'lat, lon' or a place name. Returns (lat, lon, label) or None."""
    pair = parse_latlon(text)
    if pair:
        return pair[0], pair[1], f"{pair[0]:.5f}, {pair[1]:.5f}"
    if not text or not text.strip():
        return None
    return geocode(text.strip())
