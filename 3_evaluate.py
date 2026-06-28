# ============================================
#  RoadSense — Step 3: Evaluate & Graphs
#
#  Shows colourful popup windows in VS Code:
#  1. Training loss & metric curves
#  2. Confusion matrix
#  3. Precision-Recall curve
#  4. Sample detections grid (6 images)
#  5. Severity breakdown — bar + donut chart
#
#  All graphs also saved to: output/graphs/
# ============================================

import os
import csv
import glob
import random
import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from ultralytics import YOLO

matplotlib.use("TkAgg")   # shows popup windows in VS Code terminal

# Colour Palette
C_BG     = "#0f1117"
C_CARD   = "#1a1f2e"
C_BORDER = "#2a3250"
C_TEXT   = "#e8eaf2"
C_MUTED  = "#6b7a9f"
C_AMBER  = "#f59e0b"
C_BLUE   = "#3b82f6"
C_GREEN  = "#22c55e"
C_ORANGE = "#f97316"
C_RED    = "#ef4444"
C_PURPLE = "#a855f7"
C_TEAL   = "#14b8a6"

MODEL_PATH  = "model/best.pt"
PLOTS_DIR   = "model/plots"
VALID_IMGS  = "Dataset/valid/images"
GRAPHS_DIR  = "output/graphs"        # all graphs saved here
CONF        = 0.40
SAMPLE_N    = 6

SEV_COLORS_CV = {
    "Small":  (80,  200, 0),
    "Medium": (0,   165, 255),
    "Large":  (60,  20,  220),
}
SEV_COLORS_HEX = {
    "Small":  C_GREEN,
    "Medium": C_ORANGE,
    "Large":  C_RED,
}
BORDER_COLORS = [C_RED, C_ORANGE, C_GREEN, C_BLUE, C_PURPLE, C_AMBER]


def setup():
    """Apply dark theme + create output folder."""
    Path(GRAPHS_DIR).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor":  C_BG,
        "axes.facecolor":    C_CARD,
        "axes.edgecolor":    C_BORDER,
        "axes.labelcolor":   C_TEXT,
        "axes.titlecolor":   C_TEXT,
        "axes.titlesize":    13,
        "axes.labelsize":    11,
        "xtick.color":       C_MUTED,
        "ytick.color":       C_MUTED,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "text.color":        C_TEXT,
        "grid.color":        C_BORDER,
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "font.family":       "sans-serif",
        "font.size":         11,
        "legend.facecolor":  C_CARD,
        "legend.edgecolor":  C_BORDER,
    })


def classify_severity(area):
    if area < 10_000:   return "Small"
    elif area < 30_000: return "Medium"
    else:               return "Large"


def check_model():
    if not Path(MODEL_PATH).exists():
        print(f"\n  ✗ Model not found: {MODEL_PATH}")
        print("    Run  python 2_train.py  first.\n")
        exit()


def save_and_show(fig, filename, title):
    """Save figure to output/graphs/ then show popup."""
    out = os.path.join(GRAPHS_DIR, filename)
    fig.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=C_BG, edgecolor="none")
    print(f"        Saved → {out}")
    plt.show()


# GRAPH 1: Training loss curves/ 
def show_training_plots():
    print("  [1/5] Training loss & metric curves...")

    csv_file = Path(PLOTS_DIR) / "results.csv"
    if not csv_file.exists():
        print("        ⚠ results.csv not found — skipping\n")
        return

    rows = []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k.strip(): v.strip() for k, v in row.items()})

    epochs = list(range(1, len(rows) + 1))

    def get_col(keyword):
        key = next((k for k in rows[0] if keyword in k), None)
        if not key:
            return [0] * len(rows)
        try:    return [float(r[key]) for r in rows]
        except: return [0] * len(rows)

    metrics = [
        ("Box Loss",   get_col("box_loss"),   C_RED,    "Loss"),
        ("Class Loss", get_col("cls_loss"),   C_ORANGE, "Loss"),
        ("DFL Loss",   get_col("dfl_loss"),   C_PURPLE, "Loss"),
        ("mAP@50",     get_col("mAP50"),      C_AMBER,  "Score"),
        ("Precision",  get_col("precision"),  C_GREEN,  "Score"),
        ("Recall",     get_col("recall"),     C_BLUE,   "Score"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.patch.set_facecolor(C_BG)
    fig.suptitle("Training Results — Loss & Metrics over Epochs",
                 fontsize=16, fontweight="bold", color=C_AMBER, y=1.01)

    for ax, (title_, vals, color, ylabel) in zip(axes.flatten(), metrics):
        ax.set_facecolor(C_CARD)

        # Shaded area
        ax.fill_between(epochs, vals, alpha=0.15, color=color)

        # Main line
        ax.plot(epochs, vals, color=color, linewidth=2.5,
                marker="o", markersize=4,
                markerfacecolor=color, markeredgecolor=C_BG,
                markeredgewidth=1)

        # Min/max annotations
        if vals:
            best_idx = vals.index(min(vals)) if "Loss" in ylabel else vals.index(max(vals))
            best_val = vals[best_idx]
            ax.annotate(
                f"{'min' if 'Loss' in ylabel else 'max'}: {best_val:.3f}",
                xy=(epochs[best_idx], best_val),
                xytext=(8, 8), textcoords="offset points",
                fontsize=9, color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=1),
            )

        ax.set_title(title_, color=C_TEXT, fontsize=12, pad=6)
        ax.set_xlabel("Epoch", color=C_MUTED, fontsize=10)
        ax.set_ylabel(ylabel, color=C_MUTED, fontsize=10)
        ax.grid(True, alpha=0.4)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)

    fig.text(0.5, -0.01,
             "Close this window to see the next graph →",
             ha="center", fontsize=10, color=C_MUTED, style="italic")

    plt.tight_layout()
    save_and_show(fig, "1_training_curves.png", "training curves")
    print("        ✓ Done\n")


# GRAPH 2: Confusion matrix  
def show_confusion_matrix():
    print("  [2/5] Confusion matrix...")

    cm_file = Path(PLOTS_DIR) / "confusion_matrix_normalized.png"
    if not cm_file.exists():
        cm_file = Path(PLOTS_DIR) / "confusion_matrix.png"
    if not cm_file.exists():
        print("        ⚠ Confusion matrix not found — skipping\n")
        return

    img = mpimg.imread(str(cm_file))

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    ax.imshow(img)
    ax.axis("off")

    fig.suptitle("Confusion Matrix",
                 fontsize=16, fontweight="bold", color=C_BLUE)

    for spine in ax.spines.values():
        spine.set_edgecolor(C_BLUE)
        spine.set_linewidth(2)
        spine.set_visible(True)

    fig.text(0.5, 0.01,
             "Close this window to see the next graph →",
             ha="center", fontsize=10, color=C_MUTED, style="italic")

    plt.tight_layout()
    save_and_show(fig, "2_confusion_matrix.png", "confusion matrix")
    print("        ✓ Done\n")


# GRAPH 3: PR curve
def show_pr_curve():
    print("  [3/5] Precision-Recall curve...")

    pr_file = Path(PLOTS_DIR) / "PR_curve.png"
    if not pr_file.exists():
        print("        ⚠ PR_curve.png not found — skipping\n")
        return

    img = mpimg.imread(str(pr_file))

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    ax.imshow(img)
    ax.axis("off")

    fig.suptitle("Precision-Recall Curve",
                 fontsize=16, fontweight="bold", color=C_GREEN)

    for spine in ax.spines.values():
        spine.set_edgecolor(C_GREEN)
        spine.set_linewidth(2)
        spine.set_visible(True)

    fig.text(0.5, 0.01,
             "Close this window to see the next graph →",
             ha="center", fontsize=10, color=C_MUTED, style="italic")

    plt.tight_layout()
    save_and_show(fig, "3_pr_curve.png", "PR curve")
    print("        ✓ Done\n")


# GRAPH 4: Sample detections grid 
def show_sample_detections(model):
    print(f"  [4/5] Sample detections — {SAMPLE_N} validation images...")

    img_paths = glob.glob(os.path.join(VALID_IMGS, "*.jpg"))
    if not img_paths:
        print(f"        ⚠ No images in {VALID_IMGS} — skipping\n")
        return []

    sample_paths   = random.sample(img_paths, min(SAMPLE_N, len(img_paths)))
    all_detections = []
    annotated_imgs = []

    for img_path in sample_paths:
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        results  = model.predict(source=img_path, conf=CONF, verbose=False)[0]
        img_dets = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area  = (x2 - x1) * (y2 - y1)
            conf  = float(box.conf[0])
            sev   = classify_severity(area)
            color = SEV_COLORS_CV[sev]

            img_dets.append({"severity": sev, "confidence": conf})
            all_detections.append({"severity": sev, "confidence": conf})

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Corner accents
            ln = 12; tk = 3
            for (px, py, dx, dy) in [
                (x1, y1,  1,  1), (x2, y1, -1,  1),
                (x1, y2,  1, -1), (x2, y2, -1, -1),
            ]:
                cv2.line(frame, (px, py), (px + dx*ln, py), color, tk)
                cv2.line(frame, (px, py), (px, py + dy*ln), color, tk)

            # Label pill
            label = f" {sev} {conf:.0%} "
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(frame,
                          (x1, y1 - th - 8), (x1 + tw + 2, y1), color, -1)
            cv2.putText(frame, label, (x1 + 1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        # HUD overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (200, 30), (8, 8, 18), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"Potholes: {len(img_dets)}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (245, 200, 50), 1)

        frame_rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (480, 300))
        annotated_imgs.append((frame_resized, len(img_dets)))

    # Build 2×3 grid
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.patch.set_facecolor(C_BG)
    fig.suptitle("Sample Detections — Validation Set",
                 fontsize=16, fontweight="bold", color=C_AMBER)

    for i, (ax, (img, count)) in enumerate(zip(axes.flatten(), annotated_imgs)):
        ax.imshow(img)
        ax.axis("off")
        border_col = BORDER_COLORS[i % len(BORDER_COLORS)]
        ax.set_title(
            f"Sample {i+1}  —  {count} pothole{'s' if count != 1 else ''}",
            fontsize=11, color=C_TEXT, pad=8,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

    # Hide unused subplots if fewer than 6 images
    for ax in axes.flatten()[len(annotated_imgs):]:
        ax.axis("off")

    fig.text(0.5, 0.01,
             "Close this window to see the next graph →",
             ha="center", fontsize=10, color=C_MUTED, style="italic")

    plt.tight_layout()
    save_and_show(fig, "4_sample_detections.png", "sample detections")
    print(f"        ✓ Done ({len(all_detections)} potholes found)\n")
    return all_detections


# GRAPH 5: Severity bar + donut
def show_severity_chart(all_detections):
    print("  [5/5] Severity breakdown chart...")

    counts = {"Small": 0, "Medium": 0, "Large": 0}
    for d in all_detections:
        counts[d["severity"]] += 1

    labels  = list(counts.keys())
    values  = list(counts.values())
    colors  = [C_GREEN, C_ORANGE, C_RED]
    total   = sum(values)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(C_BG)
    fig.suptitle("Pothole Severity Analysis",
                 fontsize=16, fontweight="bold", color=C_AMBER)

    # Bar chart 
    ax1.set_facecolor(C_CARD)
    bars = ax1.bar(labels, values, color=colors,
                   width=0.5, edgecolor=C_BG,
                   linewidth=1.5, zorder=3)

    # Glow — wider faded bar behind
    for bar, color in zip(bars, colors):
        ax1.bar(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            width=0.65,
            color=color, alpha=0.12, zorder=2,
        )

    # Value labels on top
    for bar, val in zip(bars, values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            str(val),
            ha="center", va="bottom",
            fontsize=14, fontweight="bold", color=C_TEXT,
        )

    ax1.set_title(f"Count by Severity  ({SAMPLE_N} sample images)",
                  fontsize=12, color=C_TEXT, pad=10)
    ax1.set_ylabel("Number of Potholes", color=C_MUTED)
    ax1.set_ylim(0, max(values) + 3 if any(values) else 5)
    ax1.grid(axis="y", zorder=0)
    for spine in ax1.spines.values():
        spine.set_edgecolor(C_BORDER)
    for tick, color in zip(ax1.get_xticklabels(), colors):
        tick.set_color(color)
        tick.set_fontweight("bold")
        tick.set_fontsize(12)

    # Donut chart 
    ax2.set_facecolor(C_CARD)
    if total > 0:
        wedge_props = {"edgecolor": C_BG, "linewidth": 3}
        wedges, texts, autotexts = ax2.pie(
            values,
            labels=None,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops=wedge_props,
            pctdistance=0.75,
            explode=[0.03, 0.03, 0.03],
        )
        for at in autotexts:
            at.set_fontsize(12)
            at.set_color(C_TEXT)
            at.set_fontweight("bold")

        # Donut hole
        centre = plt.Circle((0, 0), 0.5, fc=C_CARD)
        ax2.add_patch(centre)
        ax2.text(0, 0.08, str(total),
                 ha="center", va="center",
                 fontsize=22, fontweight="bold", color=C_TEXT)
        ax2.text(0, -0.14, "total",
                 ha="center", va="center",
                 fontsize=11, color=C_MUTED)

        # Legend
        patches = [
            mpatches.Patch(color=colors[i],
                           label=f"{labels[i]}  ({values[i]})")
            for i in range(3)
        ]
        ax2.legend(handles=patches, loc="lower center",
                   bbox_to_anchor=(0.5, -0.1),
                   ncol=3, frameon=False,
                   fontsize=10, labelcolor=C_TEXT)
    else:
        ax2.text(0.5, 0.5, "No potholes\ndetected",
                 ha="center", va="center",
                 transform=ax2.transAxes,
                 fontsize=13, color=C_MUTED)
        ax2.axis("off")

    ax2.set_title("Severity Distribution",
                  fontsize=12, color=C_TEXT, pad=10)
    for spine in ax2.spines.values():
        spine.set_edgecolor(C_BORDER)

    fig.text(0.5, 0.01,
             f"Total: {total} potholes  ·  {SAMPLE_N} sample images",
             ha="center", fontsize=10, color=C_MUTED, style="italic")

    plt.tight_layout()
    save_and_show(fig, "5_severity_chart.png", "severity chart")
    print("        ✓ Done\n")


# MAIN
if __name__ == "__main__":
    setup()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║    RoadSense — Evaluation & Visualisation        ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    check_model()

    print(f"  Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("  ✓ Model loaded\n")
    print("  5 colourful graphs will open as popup windows.")
    print("  Close each window to see the next one.")
    print(f"  All graphs also saved to: {GRAPHS_DIR}/\n")
    print("  ──────────────────────────────────────────────────")
    print()

    show_training_plots()
    show_confusion_matrix()
    show_pr_curve()
    all_dets = show_sample_detections(model)
    show_severity_chart(all_dets)

    print(" ╔══════════════════════════════════════════════════╗")
    print(" ║  ✓ All 5 graphs shown and saved!                 ║")
    print(f"║  Saved to → output/graphs/                       ║")
    print(" ╚══════════════════════════════════════════════════╝")
    print()
