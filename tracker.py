# Follows a pothole from frame to frame so one pothole = one database entry,
# even though the model sees it in dozens of frames while the car drives up to it.

import config

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)

class Track:
    def __init__(self, track_id, det, pos, frame):
        self.id = track_id
        self.box = det["box"]
        self.hits = 0
        self.missed = 0
        self.best_area = 0
        self.refresh(det, pos, frame)

    def refresh(self, det, pos, frame):
        self.box = det["box"]
        self.hits += 1
        self.missed = 0
        # the box is biggest when the car is closest, so that's the frame we keep:
        # it gives the most honest severity and the most accurate location
        if det["area"] >= self.best_area:
            self.best_area = det["area"]
            self.best_det = det
            self.best_pos = pos
            self.best_frame = frame.copy()

class PotholeTracker:
    def __init__(self, min_hits=None, max_missed=None, iou_thresh=0.2):
        self.min_hits = min_hits or config.MIN_HITS
        self.max_missed = max_missed or config.MAX_MISSED
        self.iou_thresh = iou_thresh
        self.tracks = []
        self.next_id = 1

    def update(self, detections, pos, frame):
        """Call once per processed frame. Returns the tracks that just ended
        (the pothole went out of view) and were seen often enough to be real."""
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(detections):
                score = iou(t.box, d["box"])
                if score >= self.iou_thresh:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)

        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            self.tracks[ti].refresh(detections[di], pos, frame)
            used_t.add(ti)
            used_d.add(di)

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1

        for di, d in enumerate(detections):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, d, pos, frame))
                self.next_id += 1

        ended = [t for t in self.tracks if t.missed > self.max_missed]
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in ended if t.hits >= self.min_hits]

    def flush(self):
        """End of video: whatever is still being tracked is finished too."""
        left = [t for t in self.tracks if t.hits >= self.min_hits]
        self.tracks = []
        return left
