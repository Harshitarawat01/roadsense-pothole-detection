# model loading, severity rule and the drawing helpers used by the live script and the app

import cv2
import config

# BGR, same colours as scripts
SEV_COLORS = {"Small":  (80, 200, 0), "Medium": (0, 165, 255), "Large":  (60, 20, 220),}
AMBER = (0, 165, 255)
RED = (60, 20, 220)

def load_model(path=None):
    from ultralytics import YOLO          # slow import, so only when needed
    path = path or config.MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}  (run 2_train.py first)")
    return YOLO(str(path))

def classify_severity(area):
    if area < config.SMALL_MAX_AREA:
        return "Small"
    elif area < config.MEDIUM_MAX_AREA:
        return "Medium"
    return "Large"

def detect(model, frame, conf=None):
    results = model.predict(source=frame, conf=conf or config.CONF,
                            iou=config.IOU, verbose=False)[0]
    found = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        area = (x2 - x1) * (y2 - y1)
        found.append({"box": [x1, y1, x2, y2], "confidence": float(box.conf[0]), "area": area, "severity": classify_severity(area),})
    return found

def draw_detections(frame, detections):
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        color = SEV_COLORS[d["severity"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f" {d['severity']} {d['confidence']:.0%} "
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
    return frame

def draw_banner(frame, text, color, row=0):
    """Solid coloured strip across the top of the frame. row 0 is the top one."""
    h = 34
    y = row * h
    cv2.rectangle(frame, (0, y), (frame.shape[1], y + h), color, -1)
    cv2.putText(frame, text, (12, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    return frame

def save_evidence(frame, detections, name):
    """Writes the frame with its boxes drawn to evidence/ and returns the path
    relative to the project folder (that's what goes in the database)."""
    config.EVIDENCE_DIR.mkdir(exist_ok=True)
    img = frame.copy()
    draw_detections(img, detections)
    path = config.EVIDENCE_DIR / name
    cv2.imwrite(str(path), img)
    return path.relative_to(config.BASE_DIR).as_posix()
