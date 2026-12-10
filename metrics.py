"""
metrics.py
----------
Shared helpers: CVC-ClinicDB video sequences, box matching, and running a model
over a folder of images once so many thresholds can be tested cheaply.
"""

import re
from pathlib import Path

import numpy as np

# Frame ranges for the 29 CVC-ClinicDB video sequences (from the dataset's official table).
SEQ_RANGES = [
    (1, 25), (26, 50), (51, 67), (68, 78), (79, 103), (104, 126), (127, 151), (152, 177),
    (178, 199), (200, 205), (206, 227), (228, 252), (253, 277), (278, 297), (298, 317),
    (318, 342), (343, 363), (364, 383), (384, 408), (409, 428), (429, 447), (448, 466),
    (467, 478), (479, 503), (504, 528), (529, 546), (547, 571), (572, 591), (592, 612),
]

CHOSEN_THRESHOLD = 0.10  # screening threshold picked in the threshold sweep
IOU_MATCH = 0.5


def frame_number(path):
    m = re.search(r"\d+", Path(path).stem)
    return int(m.group()) if m else 0


def sequence_of(frame):
    for i, (a, b) in enumerate(SEQ_RANGES, start=1):
        if a <= frame <= b:
            return i
    raise ValueError(f"frame {frame} is outside CVC-ClinicDB's 612 frames")


def weights_for(exp):
    """Fine-tuned runs are selected by recall (best_recall.pt); others use YOLO's best.pt."""
    run = Path(f"runs/{exp}/weights")
    for name in ("best_recall.pt", "best.pt"):
        if (run / name).exists():
            return run / name
    return None


def load_gt(img_path, w, h):
    lbl = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    boxes = []
    for line in lbl.read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes).reshape(-1, 4)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def match(preds, gt, t):
    """Greedy match (most confident first) at IoU >= 0.5.
    Returns (true positives, false positives, number of ground-truth boxes found)."""
    keep = sorted([p for p in preds if p[4] >= t], key=lambda p: -p[4])
    matched = set()
    for p in keep:
        best, best_j = 0, -1
        for j, g in enumerate(gt):
            if j not in matched:
                o = iou(p, g)
                if o > best:
                    best, best_j = o, j
        if best >= IOU_MATCH:
            matched.add(best_j)
    tp = len(matched)
    return tp, len(keep) - tp


def predict_folder(weights, images, model=None):
    """Run the model once at a very low threshold; returns [(image_path, preds, gt_boxes)]."""
    from ultralytics import YOLO
    model = model or YOLO(str(weights))
    out = []
    for img in images:
        r = model.predict(str(img), conf=0.01, verbose=False)[0]
        h, w = r.orig_shape
        preds = [b.xyxy[0].tolist() + [float(b.conf)] for b in r.boxes]
        out.append((img, preds, load_gt(img, w, h)))
    return out


def frame_stats(data, t):
    """Per-frame recall and false alarms per frame at threshold t."""
    tp = fp = n_gt = 0
    for _, preds, gt in data:
        a, b = match(preds, gt, t)
        tp, fp, n_gt = tp + a, fp + b, n_gt + len(gt)
    return {"recall": tp / max(n_gt, 1), "missed": n_gt - tp, "false_alarms": fp,
            "fa_per_frame": fp / max(len(data), 1), "n_gt": n_gt}
