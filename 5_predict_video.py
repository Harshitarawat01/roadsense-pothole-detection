# ============================================
#  RoadSense — Step 5: Detect in Video
#  Controls during playback:
#    Q — quit
#    P — pause / resume
#    S — save snapshot of current frame
#
#  After video ends:
#    Opens interactive summary chart in browser
# ============================================

import cv2
import argparse
import os
import time
from pathlib import Path
from ultralytics import YOLO

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── CONFIG ───────────────────────────────────
MODEL_PATH  = "model/best.pt"
DEFAULT_VID = "Dataset/sample_video.mp4"
OUTPUT_DIR  = "output"
CONF        = 0.40
IOU         = 0.50
SKIP_FRAMES = 2    # run detection every N frames (raise if slow on CPU)
# ─────────────────────────────────────────────

C_BG = "#0f1117"; C_CARD = "#1a1f2e"; C_BORDER = "#2a3250"
C_TEXT = "#e8eaf2"; C_MUTED = "#6b7a9f"; C_AMBER = "#f59e0b"
C_GREEN = "#22c55e"; C_ORANGE = "#f97316"; C_RED = "#ef4444"
C_BLUE = "#3b82f6"; C_PURPLE = "#a855f7"; C_TEAL = "#14b8a6"

SEV_COLORS_CV = {
    "Small":  (80,  200, 0),
    "Medium": (0,   165, 255),
    "Large":  (60,  20,  220),
}

T_RED = "\033[91m"; T_GREEN = "\033[92m"
T_ORANGE = "\033[93m"; T_BOLD = "\033[1m"
T_RESET = "\033[0m"; T_DIM = "\033[2m"

DARK_LAYOUT = dict(
    paper_bgcolor = C_BG,
    plot_bgcolor  = C_CARD,
    font          = dict(color=C_TEXT, family="sans-serif"),
    title_font    = dict(size=18, color=C_AMBER),
    margin        = dict(t=90, b=60, l=60, r=40),
)


def classify_severity(area):
    if area < 10_000:   return "Small"
    elif area < 30_000: return "Medium"
    else:               return "Large"


def draw_frame(frame, detections, frame_num, fps_val, session):
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        sev   = det["severity"]
        conf  = det["confidence"]
        color = SEV_COLORS_CV[sev]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        # Corner accents
        ln = 14; tk = 3
        for (px, py, dx, dy) in [
            (x1, y1,  1,  1), (x2, y1, -1,  1),
            (x1, y2,  1, -1), (x2, y2, -1, -1),
        ]:
            cv2.line(frame, (px, py), (px + dx*ln, py), color, tk)
            cv2.line(frame, (px, py), (px, py + dy*ln), color, tk)

        label = f" {sev} {conf:.0%} "
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+2, y1), color, -1)
        cv2.putText(frame, label, (x1+1, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1)

    # HUD
    total  = len(detections)
    large  = sum(1 for d in detections if d["severity"] == "Large")
    medium = sum(1 for d in detections if d["severity"] == "Medium")
    small  = sum(1 for d in detections if d["severity"] == "Small")
    s_tot  = session["Small"] + session["Medium"] + session["Large"]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (270, 115), (8, 8, 18), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "RoadSense  v1.0",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245,200,50), 1)
    cv2.putText(frame, f"Frame potholes : {total}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220,220,220), 1)
    cv2.putText(frame, f"L:{large}   M:{medium}   S:{small}",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100,100,255), 1)
    cv2.putText(frame, f"Session total  : {s_tot}",
                (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180,180,180), 1)
    cv2.putText(frame, f"Frame: {frame_num}   FPS: {fps_val:.1f}",
                (10, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,80,80), 1)

    h = frame.shape[0]
    cv2.putText(frame, "Q: quit   P: pause   S: snapshot",
                (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60,60,60), 1)
    return frame


def show_summary_chart(session, frames_processed, vid_name, frame_history):
    labels = ["Small", "Medium", "Large"]
    values = [session["Small"], session["Medium"], session["Large"]]
    colors = [C_GREEN, C_ORANGE, C_RED]
    total  = sum(values)

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type":"bar"}, {"type":"pie"}]],
        subplot_titles=["Total Detections by Severity", "Severity Distribution"],
        horizontal_spacing=0.15,
    )

    # Bar chart
    fig.add_trace(
        go.Bar(
            x=labels, y=values,
            marker=dict(color=colors,
                        line=dict(color=C_BG, width=2),
                        opacity=0.9),
            text=values,
            textposition="outside",
            textfont=dict(size=15, color=C_TEXT),
            hovertemplate="%{x}<br>Count: %{y}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.update_xaxes(tickfont=dict(color=C_TEXT, size=13),
                     gridcolor=C_BORDER, row=1, col=1)
    fig.update_yaxes(gridcolor=C_BORDER, tickfont=dict(color=C_MUTED),
                     title_text="Number of Detections",
                     title_font=dict(color=C_MUTED), row=1, col=1)

    # Donut
    fig.add_trace(
        go.Pie(
            labels=labels, values=values,
            hole=0.52,
            marker=dict(colors=colors, line=dict(color=C_BG, width=3)),
            textfont=dict(size=13, color=C_TEXT),
            hovertemplate="%{label}<br>Count: %{value}<br>%{percent}<extra></extra>",
            pull=[0.03, 0.03, 0.03],
        ),
        row=1, col=2,
    )
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px'>total</span>",
        x=0.82, y=0.5,
        font=dict(size=18, color=C_TEXT),
        showarrow=False,
    )

    fig.update_layout(
        **DARK_LAYOUT,
        title=(f"RoadSense — Video Detection Summary<br>"
               f"<sup style='color:{C_MUTED}'>"
               f"{vid_name}  ·  {frames_processed} frames  ·  {total} total detections"
               f"</sup>"),
        height=520,
    )
    for ann in fig.layout.annotations:
        ann.font.color = C_TEXT
        ann.font.size  = 12

    fig.show()


def predict_video(model, video_path):
    source = 0 if video_path == "0" else video_path
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"\n  {T_RED}✗ Could not open: {video_path}{T_RESET}\n")
        return

    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n  Video      : {video_path}")
    print(f"  Resolution : {width} × {height}  |  FPS: {fps}")
    print()
    print("  ─────────────────────────────────────────")
    print("   Q = quit   P = pause/resume   S = snapshot")
    print("  ─────────────────────────────────────────\n")

    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    vid_name = Path(video_path).stem if video_path != "0" else "webcam"
    out_path = os.path.join(OUTPUT_DIR, f"result_{vid_name}.mp4")
    writer   = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    session         = {"Small": 0, "Medium": 0, "Large": 0}
    frame_num       = 0
    frames_proc     = 0
    paused          = False
    last_dets       = []
    fps_val         = 0.0
    snap_counter    = 0
    frame_history   = []

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            print("  Quit pressed.")
            break
        if key == ord("p"):
            paused = not paused
            print(f"  {'PAUSED' if paused else 'RESUMED'}")
            continue
        if key == ord("s"):
            snap_counter += 1
            snap = os.path.join(OUTPUT_DIR, f"snapshot_{snap_counter}.jpg")
            cv2.imwrite(snap, frame)
            print(f"  Snapshot saved: {snap}")

        if paused:
            cv2.imshow("RoadSense — Video Detection (Q=quit P=pause)", frame)
            continue

        if frame_num % SKIP_FRAMES == 0:
            t0      = time.time()
            results = model.predict(source=frame, conf=CONF,
                                    iou=IOU, verbose=False)[0]
            fps_val = 1.0 / max(time.time() - t0, 1e-6)
            frames_proc += 1
            last_dets = []

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2-x1)*(y2-y1)
                conf = float(box.conf[0])
                sev  = classify_severity(area)
                last_dets.append({"box":[x1,y1,x2,y2],
                                  "confidence":conf, "severity":sev})
                session[sev] += 1

            if last_dets:
                c = {s: sum(1 for d in last_dets if d["severity"]==s)
                     for s in ["Large","Medium","Small"]}
                print(f"  Frame {frame_num:>5} | "
                      f"Detected: {len(last_dets)} | "
                      f"L:{c['Large']} M:{c['Medium']} S:{c['Small']} | "
                      f"FPS:{fps_val:.1f}")

            frame_history.append(len(last_dets))

        annotated = draw_frame(frame.copy(), last_dets, frame_num, fps_val, session)
        writer.write(annotated)
        cv2.imshow("RoadSense — Video Detection (Q=quit P=pause)", annotated)

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    total = sum(session.values())
    print()
    print(" ╔══════════════════════════════════════════════════╗")
    print(" ║         Detection Complete — Summary             ║")
    print(" ╠══════════════════════════════════════════════════╣")
    print(f"║  Frames processed  :  {frames_proc:<26}          ║")
    print(f"║  Small potholes    :  {session['Small']:<26}     ║")
    print(f"║  Medium potholes   :  {session['Medium']:<26}    ║")
    print(f"║  Large potholes    :  {session['Large']:<26}     ║")
    print(f"║  Total detections  :  {total:<26}                ║")
    print(f"║  Video saved  →    :  {out_path:<26}             ║")
    print(" ╚══════════════════════════════════════════════════╝")
    print()
    print("  Opening interactive summary chart in browser...")
    show_summary_chart(session, frames_proc, vid_name, frame_history)


# ── MAIN ─────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=DEFAULT_VID)
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║     RoadSense — Pothole Detection on Video       ║")
    print("╚══════════════════════════════════════════════════╝")

    if not Path(MODEL_PATH).exists():
        print(f"\n  {T_RED}✗ Model not found: {MODEL_PATH}{T_RESET}")
        print("    Run  python 2_train.py  first.\n")
        exit()

    print(f"\n  Loading model...")
    model = YOLO(MODEL_PATH)
    print("  ✓ Model ready")

    predict_video(model, args.video)

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║  ✓ All done! Check output/ for saved results.    ║")
    print("╚══════════════════════════════════════════════════╝")
    print()
