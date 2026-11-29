#  RoadSense — Step 5: Detect in Video
#  Controls during playback:
#    Q — quit
#    P — pause / resume
#    S — save snapshot of current frame
#  After video ends:
#    Opens interactive summary chart in browser
 
import cv2
import argparse
import os
import time
from pathlib import Path
from ultralytics import YOLO

# CONFIG  
MODEL_PATH  = "model/best.pt"
DEFAULT_VID = "Dataset/sample_video.mp4"
OUTPUT_DIR  = "output"
CONF        = 0.40
IOU         = 0.50
SKIP_FRAMES = 2    # run detection every N frames (raise if slow on CPU)

C_BG = "#0f1117"; C_CARD = "#1a1f2e"; C_BORDER = "#2a3250"
C_TEXT = "#e8eaf2"; C_MUTED = "#6b7a9f"; C_AMBER = "#f59e0b"
C_GREEN = "#22c55e"; C_ORANGE = "#f97316"; C_RED = "#ef4444"
C_BLUE = "#3b82f6"; C_PURPLE = "#a855f7"; C_TEAL = "#14b8a6"

SEV_COLORS_CV = {"Small":  (80,  200, 0), "Medium": (0,   165, 255), "Large":  (60,  20,  220),}

T_RED = "\033[91m"; T_GREEN = "\033[92m"
T_ORANGE = "\033[93m"; T_BOLD = "\033[1m"
T_RESET = "\033[0m"; T_DIM = "\033[2m"

def classify_severity(area):
    if area < 10_000: return "Small"
    elif area < 30_000: return "Medium"
    else: return "Large"

def draw_frame(frame, detections, frame_num, fps_val, session):
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        sev = det["severity"]
        conf = det["confidence"]
        color = SEV_COLORS_CV[sev]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        # Corner accents
        ln = 14; tk = 3
        for (px, py, dx, dy) in [(x1, y1,  1,  1), (x2, y1, -1,  1),
                                 (x1, y2,  1, -1), (x2, y2, -1, -1),]:
             cv2.line(frame, (px, py), (px + dx*ln, py), color, tk)
             cv2.line(frame, (px, py), (px, py + dy*ln), color, tk)

        label = f" {sev} {conf:.0%} "
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+2, y1), color, -1)
        cv2.putText(frame, label, (x1+1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1)

    # HUD
    total  = len(detections)
    large  = sum(1 for d in detections if d["severity"] == "Large")
    medium = sum(1 for d in detections if d["severity"] == "Medium")
    small  = sum(1 for d in detections if d["severity"] == "Small")
    s_tot  = session["Small"] + session["Medium"] + session["Large"]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (270, 115), (8, 8, 18), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "RoadSense  v1.0", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245,200,50), 1)
    cv2.putText(frame, f"Frame potholes : {total}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220,220,220), 1)
    cv2.putText(frame, f"L:{large}   M:{medium}   S:{small}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100,100,255), 1)
    cv2.putText(frame, f"Session total  : {s_tot}", (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180,180,180), 1)
    cv2.putText(frame, f"Frame: {frame_num}   FPS: {fps_val:.1f}", (10, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,80,80), 1)

    h = frame.shape[0]
    cv2.putText(frame, "Q: quit   P: pause   S: snapshot", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60,60,60), 1)
    return frame

def show_summary_chart(session, frames_processed, vid_name, frame_history):
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    import matplotlib.pyplot as plt

    labels = ["Small", "Medium", "Large"]
    values = [session["Small"], session["Medium"], session["Large"]]
    colors = [C_GREEN, C_ORANGE, C_RED]
    total  = sum(values)

    fig, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(12, 5.5), facecolor=C_BG)
    fig.suptitle("RoadSense - Video Detection Summary", color=C_AMBER, fontsize=17, fontweight="bold", y=0.97)
    fig.text(0.5, 0.89, f"{vid_name}  |  {frames_processed} frames  |  {total} total detections", ha="center", color=C_MUTED, fontsize=10)

    # bar chart
    ax_bar.set_facecolor(C_CARD)
    bars = ax_bar.bar(labels, values, color=colors, edgecolor=C_BG, linewidth=2)
    ax_bar.bar_label(bars, color=C_TEXT, fontsize=13, padding=4)
    ax_bar.set_title("Total Detections by Severity", color=C_TEXT, fontsize=12, pad=12)
    ax_bar.set_ylabel("Number of Detections", color=C_MUTED)
    ax_bar.set_ylim(0, max(values + [1]) * 1.18)
    ax_bar.tick_params(axis="x", colors=C_TEXT, labelsize=12)
    ax_bar.tick_params(axis="y", colors=C_MUTED)
    ax_bar.grid(axis="y", color=C_BORDER, linewidth=0.8)
    ax_bar.set_axisbelow(True)
    for spine in ax_bar.spines.values():
        spine.set_color(C_BORDER)

    # donut
    ax_pie.set_facecolor(C_BG)
    if total:
        ax_pie.pie(values, labels=labels, colors=colors, startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.45, edgecolor=C_BG, linewidth=3),
                   autopct=lambda p: f"{p:.0f}%" if p > 0 else "", pctdistance=0.78,
                   textprops=dict(color=C_TEXT, fontsize=11))
    else:
        # nothing detected: grey ring so the donut still looks like a donut
        ax_pie.pie([1], colors=[C_BORDER], startangle=90, wedgeprops=dict(width=0.45, edgecolor=C_BG, linewidth=3))
    ax_pie.text(0, 0, f"{total}\ntotal", ha="center", va="center", color=C_TEXT, fontsize=18, fontweight="bold")
    ax_pie.set_title("Severity Distribution", color=C_TEXT, fontsize=12, pad=12)
    ax_pie.set_aspect("equal")

    plt.tight_layout(rect=[0, 0, 1, 0.86])

    graphs_dir = os.path.join(OUTPUT_DIR, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    fig.savefig(os.path.join(graphs_dir, "video_summary.png"), dpi=150, facecolor=C_BG)
    plt.show()


def predict_video(model, video_path):
    source = 0 if video_path == "0" else video_path
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"\n {T_RED} Could not open: {video_path}{T_RESET}\n")
        return

    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n Video : {video_path}")
    print(f"  Resolution : {width} × {height}  |  FPS: {fps}")
    print("\n Q = quit   P = pause/resume   S = snapshot \n")

    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    vid_name = Path(video_path).stem if video_path != "0" else "webcam"
    out_path = os.path.join(OUTPUT_DIR, f"result_{vid_name}.mp4")
    writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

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
            results = model.predict(source=frame, conf=CONF, iou=IOU, verbose=False)[0]
            fps_val = 1.0 / max(time.time() - t0, 1e-6)
            frames_proc += 1
            last_dets = []

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2-x1)*(y2-y1)
                conf = float(box.conf[0])
                sev  = classify_severity(area)
                last_dets.append({"box":[x1,y1,x2,y2], "confidence":conf, "severity":sev})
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
 
    print("  Detection Complete — Summary")
    print(f" Frames processed : {frames_proc:<26} ")
    print(f" Small potholes : {session['Small']:<26} ")
    print(f" Medium potholes : {session['Medium']:<26} ")
    print(f" Large potholes : {session['Large']:<26} ")
    print(f" Total detections : {total:<26}  ")
    print(f" Video saved : {out_path:<26}  ")
 
    print("Opening summary chart (also saved to output/graphs/video_summary.png)...")
    show_summary_chart(session, frames_proc, vid_name, frame_history)


# MAIN  
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=DEFAULT_VID)
    args = parser.parse_args()
 
    print("RoadSense — Pothole Detection on Video")

    if not Path(MODEL_PATH).exists():
        print(f"\n  {T_RED} Model not found: {MODEL_PATH}{T_RESET}")
        print("Run  python 2_train.py  first.\n")
        exit()

    print(f"\n  Loading model...")
    model = YOLO(MODEL_PATH)
    print("Model ready")

    predict_video(model, args.video)

 
    print("All done! Check output/ for saved results.")
