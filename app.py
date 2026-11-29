#  RoadSense - Streamlit app
#  Pages: live map / report a pothole (citizens) / authority panel
 
import os
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import config
import db_helper as db
from detector import detect, draw_detections, save_evidence
from geo_utils import haversine_m, resolve_location

st.set_page_config(page_title="RoadSense", page_icon="🛣️", layout="wide")

SEV_HEX = {"Large": "#E53935", "Medium": "#FB8C00", "Small": "#43A047"}
SEV_SIZE = {"Large": 4, "Medium": 3, "Small": 2}      # circle size on the map, in metres

@st.cache_resource(show_spinner="Loading the detection model...")
def get_model():
    from detector import load_model
    return load_model()

# map page
def page_map():
    st.title("RoadSense - pothole map")
    potholes = db.get_active_potholes()
    if not potholes:
        st.info("No active potholes yet. Run 7_live_detect.py, or report one from the "
                "'Report a pothole' page.")
        return

    df = pd.DataFrame(potholes)

    col_a, col_b = st.columns([3, 1])
    place = col_a.text_input("Search an area",
                             placeholder="a place name, or  28.6139, 77.2090")
    radius_km = col_b.slider("Radius (km)", 0.1, 10.0, 1.0, 0.1)
    picked = st.multiselect("Severity", list(SEV_HEX), default=list(SEV_HEX))
    df = df[df["severity"].isin(picked)]

    if place.strip():
        found = resolve_location(place)
        if found is None:
            st.warning("Couldn't find that place (it needs internet). "
                       "Try typing coordinates instead, like 28.6139, 77.2090.")
        elif not df.empty:
            lat, lon, label = found
            near = df.apply(lambda r: haversine_m(lat, lon, r["latitude"], r["longitude"])
                            <= radius_km * 1000, axis=1)
            df = df[near]
            st.caption(f"Potholes within {radius_km:g} km of {label}")

    df = df.reset_index(drop=True)     # st.map's colour option misbehaves if the index doesn't start at 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active potholes shown", len(df))
    for col, sev in zip((c2, c3, c4), ("Large", "Medium", "Small")):
        col.metric(sev, int((df["severity"] == sev).sum()))

    if df.empty:
        st.info("Nothing matches that search.")
        return

    df["color"] = df["severity"].map(SEV_HEX)
    df["size"] = df["severity"].map(SEV_SIZE)
    st.map(df, latitude="latitude", longitude="longitude", color="color", size="size")
    st.markdown(":red_circle: Large &nbsp;&nbsp; :orange_circle: Medium &nbsp;&nbsp; :green_circle: Small")

    st.dataframe(df[["id", "severity", "latitude", "longitude", "source",
                     "clean_pass_count", "created_at"]], hide_index=True)


# citizen page
def read_frames(upload):
    """Photo -> [frame]. Video -> up to 20 frames spread across it."""
    data = upload.getvalue()
    suffix = Path(upload.name).suffix.lower()
    if suffix not in (".mp4", ".mov", ".avi"):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return [] if img is None else [img]

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.close()
    frames = []
    cap = cv2.VideoCapture(tmp.name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for idx in np.linspace(0, max(total - 1, 0), num=min(20, max(total, 1)), dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    try:
        os.remove(tmp.name)
    except OSError:
        pass
    return frames

def show_bgr(img, caption):
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=caption)

def submit_report(upload, typed, auto):
    if upload is None:
        st.error("Please upload a photo or video first.")
        return

    if typed.strip():
        found = resolve_location(typed)
        if found is None:
            st.error("Couldn't understand that location. Type coordinates like 28.6139, 77.2090, "
                     "or check your internet connection if you typed a place name.")
            return
        lat, lon, label = found
    elif auto:
        lat, lon = auto
        label = f"{lat:.5f}, {lon:.5f}"
    else:
        st.error("Please tell us where the pothole is.")
        return

    frames = read_frames(upload)
    if not frames:
        st.error("Couldn't read that file. Try a JPG/PNG photo or an MP4 video.")
        return

    model = get_model()
    best = None                                   # (frame, detections, biggest detection)
    with st.spinner("Checking for a pothole..."):
        for frame in frames:
            dets = detect(model, frame)
            for d in dets:
                if best is None or d["area"] > best[2]["area"]:
                    best = (frame, dets, d)

    if best is None:
        show_bgr(frames[0], "Nothing detected")
        st.warning("The model couldn't find a pothole in this file, so nothing was saved. "
                   "A clearer, closer photo usually helps.")
        return

    frame, dets, main_det = best
    shown = frame.copy()
    draw_detections(shown, dets)
    show_bgr(shown, f"{main_det['severity']} pothole, {main_det['confidence']:.0%} confidence")

    pid, is_new = db.save_pothole(lat, lon, main_det["severity"], main_det["confidence"], "citizen")
    if is_new:
        db.set_image_path(pid, save_evidence(frame, dets, f"citizen_{pid}.jpg"))
        st.success(f"Thanks! Pothole #{pid} ({main_det['severity']}) was added at {label}.")
    else:
        st.info(f"This pothole is already on the map (#{pid}), so it wasn't added again. Thanks for reporting!")

def page_report():
    st.title("Report a pothole")
    st.write("Upload a photo or short video and tell us where it is. "
             "The same detection model used on dashcam video checks it before it's saved.")

    upload = st.file_uploader("Photo or video of the pothole",
                              type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])

    st.subheader("Where is it?")
    typed = st.text_input("Type the location",
                          placeholder="an address / place name, or  28.6139, 77.2090")

    auto = None
    with st.expander("...or use this device's location"):
        try:
            from streamlit_geolocation import streamlit_geolocation
        except ImportError:
            st.caption("Optional: pip install streamlit-geolocation to enable this button.")
        else:
            g = streamlit_geolocation()
            if g and g.get("latitude") is not None:
                auto = (g["latitude"], g["longitude"])
                st.success(f"Got your location: {auto[0]:.5f}, {auto[1]:.5f}")
            st.caption("Browsers only share location on https or localhost, and a laptop's "
                       "location can be off by a long way. If you typed a location above, that is used instead.")

    if st.button("Check and submit", type="primary"):
        submit_report(upload, typed, auto)

# authority page
def page_authority():
    st.title("Authority panel")
    if not st.session_state.get("authority_ok"):
        pw = st.text_input("Password", type="password")
        if st.button("Log in"):
            if config.AUTHORITY_PASSWORD and pw == config.AUTHORITY_PASSWORD:
                st.session_state["authority_ok"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
        return

    if st.sidebar.button("Log out"):
        st.session_state["authority_ok"] = False
        st.rerun()

    active = db.get_active_potholes()
    st.subheader(f"Active potholes ({len(active)})")
    if not active:
        st.info("Nothing to repair right now.")
    else:
        df = pd.DataFrame(active)
        st.dataframe(df[["id", "severity", "latitude", "longitude", "source",
                         "clean_pass_count", "created_at"]], hide_index=True)

        pick = st.selectbox("Pick a pothole", [p["id"] for p in active],
                            format_func=lambda i: next(
                                f"#{p['id']}  {p['severity']}  ({p['latitude']:.5f}, {p['longitude']:.5f})"
                                for p in active if p["id"] == i))
        row = next(p for p in active if p["id"] == pick)
        left, right = st.columns([2, 1])
        img_path = config.BASE_DIR / row["image_path"] if row["image_path"] else None
        if img_path and img_path.exists():
            left.image(str(img_path), caption=f"Pothole #{pick}")
        else:
            left.caption("No photo saved for this one.")
        right.write(f"**Severity:** {row['severity']}")
        right.write(f"**Reported by:** {row['source']}")
        right.write(f"**Clean dashcam passes:** {row['clean_pass_count']} of {config.CLEAN_PASSES_NEEDED}")
        if right.button("Mark as repaired", type="primary"):
            db.mark_repaired(pick, by="Authority")
            st.rerun()

    st.subheader("Recently repaired")
    done = db.get_repaired_potholes(20)
    if done:
        df = pd.DataFrame(done)
        st.dataframe(df[["id", "severity", "verified_by", "repaired_at", "latitude", "longitude"]],
                     hide_index=True)
    else:
        st.caption("None yet.")

# main
def main():
    try:
        db.ping()
    except Exception as e:
        st.error(f"Can't reach the database: {e}")
        st.write("Check that MySQL is running, the settings in config.py are right, "
                 "and that you've run `python 6_setup_database.py`.")
        st.stop()

    page = st.sidebar.radio("Go to", ["Live map", "Report a pothole", "Authority panel"])
    refresh = False
    if page == "Live map":
        refresh = st.sidebar.checkbox("Auto-refresh every 5 s")

    {"Live map": page_map, "Report a pothole": page_report, "Authority panel": page_authority}[page]()

    if refresh:
        time.sleep(5)
        st.rerun()

if __name__ == "__main__":
    main()
