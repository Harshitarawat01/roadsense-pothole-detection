# ============================================
#  RoadSense — Step 4: Detect in an Image
#  - Picks a random validation image if none given
#  - Shows annotated image in a popup window
#  - Saves result to output/ folder
# ============================================

import cv2
import argparse
import random
import glob
import os
from pathlib import Path
from ultralytics import YOLO

# CONFIG 
MODEL_PATH = "model/best.pt"
VALID_IMGS = "Dataset/valid/images"
OUTPUT_DIR = "output"
CONF       = 0.40
IOU        = 0.50

SEV_COLORS = {
    "Small":  (80,  200, 0),
    "Medium": (0,   165, 255),
    "Large":  (60,  20,  220),
}

T_RED = "\033[91m"; T_GREEN = "\033[92m"
T_ORANGE = "\033[93m"; T_BLUE = "\033[94m"
T_BOLD = "\033[1m"; T_RESET = "\033[0m"; T_DIM = "\033[2m"


def classify_severity(area):
    if area < 10_000:   return "Small"
    elif area < 30_000: return "Medium"
    else:               return "Large"


def sev_terminal_color(sev):
    return {"Small": T_GREEN, "Medium": T_ORANGE, "Large": T_RED}.get(sev, "")


def draw_boxes(frame, detections):
    # Semi-transparent HUD
    panel_h = 36 + len(detections) * 22
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (310, max(panel_h, 36)), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, f"RoadSense  |  {len(detections)} pothole(s) found",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 200, 50), 1)
    for i, det in enumerate(detections):
        color = SEV_COLORS[det["severity"]]
        cv2.putText(frame,
                    f"  #{i+1} {det['severity']} — {det['confidence']:.0%}",
                    (10, 50 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        sev   = det["severity"]
        conf  = det["confidence"]
        color = SEV_COLORS[sev]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Corner accents
        ln = 14; tk = 3
        for (px, py, dx, dy) in [
            (x1, y1,  1,  1), (x2, y1, -1,  1),
            (x1, y2,  1, -1), (x2, y2, -1, -1),
        ]:
            cv2.line(frame, (px, py), (px + dx*ln, py), color, tk)
            cv2.line(frame, (px, py), (px, py + dy*ln), color, tk)

        # Label pill
        label = f" {sev}  {conf:.0%} "
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+2, y1), color, -1)
        cv2.putText(frame, label, (x1+1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

    return frame


def predict_image(model, image_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"\n  {T_RED}✗ Could not read: {image_path}{T_RESET}\n")
        return

    results = model.predict(
        source=image_path, conf=CONF, iou=IOU, verbose=False
    )[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        area = (x2 - x1) * (y2 - y1)
        conf = float(box.conf[0])
        sev  = classify_severity(area)
        detections.append({
            "box": [x1, y1, x2, y2],
            "confidence": conf,
            "severity":   sev,
            "area_px2":   area,
        })

    detections.sort(key=lambda d: {"Large":0,"Medium":1,"Small":2}[d["severity"]])

    # Print results
    print(f"\n  {T_BOLD}Image   :{T_RESET} {image_path}")
    print(f"  {T_BOLD}Found   :{T_RESET} {len(detections)} pothole(s)\n")

    if detections:
        print(f"  {T_DIM}{'#':<4}{'Severity':<10}{'Confidence':<14}{'Area (px²)':<14}Box{T_RESET}")
        print("  " + "─" * 60)
        for i, d in enumerate(detections, 1):
            tc  = sev_terminal_color(d["severity"])
            box = f"[{d['box'][0]}, {d['box'][1]}, {d['box'][2]}, {d['box'][3]}]"
            print(f"  {tc}{i:<4}{d['severity']:<10}{T_RESET}"
                  f"{d['confidence']:.2f}          "
                  f"{d['area_px2']:>10,}    {T_DIM}{box}{T_RESET}")
    else:
        print(f"  {T_GREEN}✓ No potholes detected — road looks clear!{T_RESET}")

    # Save output
    annotated = draw_boxes(frame.copy(), detections)
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"result_{Path(image_path).stem}.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"\n  {T_BLUE}Saved   :{T_RESET} {out_path}")

    # Resize if too large for screen
    h, w = annotated.shape[:2]
    if max(h, w) > 900:
        scale     = 900 / max(h, w)
        annotated = cv2.resize(annotated, (int(w*scale), int(h*scale)))

    print(f"\n  {T_DIM}Popup window open — press any key to close{T_RESET}\n")
    cv2.imshow("RoadSense — Pothole Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# MAIN  
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║     RoadSense — Pothole Detection on Image       ║")
    print("╚══════════════════════════════════════════════════╝")

    if not Path(MODEL_PATH).exists():
        print(f"\n  {T_RED}✗ Model not found: {MODEL_PATH}{T_RESET}")
        print("    Run  python 2_train.py  first.\n")
        exit()

    print(f"\n  Loading model...")
    model = YOLO(MODEL_PATH)
    print("  ✓ Model ready")

    if args.image:
        image_path = args.image
    else:
        imgs = glob.glob(f"{VALID_IMGS}/*.jpg")
        if not imgs:
            print(f"\n  {T_RED}✗ No images in {VALID_IMGS}{T_RESET}\n")
            exit()
        image_path = random.choice(imgs)
        print("  No image given — picking random validation image")

    predict_image(model, image_path)

    print("╔══════════════════════════════════════════════════╗")
    print("║  ✓ Done!  Next: python 5_predict_video.py        ║")
    print("╚══════════════════════════════════════════════════╝")
    print()
