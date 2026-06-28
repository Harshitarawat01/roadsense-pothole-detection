# ============================================
#  RoadSense — Step 2: Train YOLOv8
#  - Trains on pothole images
#  - 20 epochs 
#  - Saves best model to:  model/best.pt
# ============================================

import os
import time
import shutil
from pathlib import Path
from ultralytics import YOLO

# CONFIG
DATA_YAML  = "data.yaml"
EPOCHS     = 20           # 20 epochs  
BATCH      = 8             
IMG_SIZE   = 640
DEVICE     = "cpu"         
SAVE_DIR   = "model"      # best.pt will be saved here directly

TEMP_PROJECT = "runs/detect/runs_temp"
TEMP_NAME    = "train"

def check_dataset():
    yaml = Path(DATA_YAML)
    if not yaml.exists():
        print(f"\n  ✗ data.yaml not found.")
        print("    Make sure data.yaml is in your roadsense_6sem/ folder.\n")
        exit()
    if not Path("Dataset/train/images").exists():
        print("\n  ✗ Dataset/train/images not found.")
        print("    Make sure your Dataset folder is inside roadsense_6sem/\n")
        exit()


def print_banner():
    train_count = len(list(Path("Dataset/train/images").glob("*.jpg")))
    valid_count = len(list(Path("Dataset/valid/images").glob("*.jpg")))
    print()
    print(" ╔══════════════════════════════════════════════════╗")
    print(" ║     RoadSense — Pothole Detection Training       ║")
    print(" ╠══════════════════════════════════════════════════╣")
    print(f"║  Train images  :  {train_count:<6}               ║")
    print(f"║  Valid images  :  {valid_count:<6}               ║")
    print(f"║  Epochs        :  {EPOCHS:<6}                    ║")
    print(f"║  Device        :  {DEVICE:<6}                    ║")
    print(f"║  Model saved → :  {SAVE_DIR}/best.pt             ║")
    print(" ╚══════════════════════════════════════════════════╝")
    print()
    print("  Training starting — this runs once and saves permanently.")


def save_model(temp_weights):
    """Copy best.pt from temp training folder → model/best.pt"""
    Path(SAVE_DIR).mkdir(exist_ok=True)
    dest = Path(SAVE_DIR) / "best.pt"
    shutil.copy(temp_weights, dest)
    # Clean up temp training folder
    shutil.rmtree(TEMP_PROJECT, ignore_errors=True)
    return dest


# MAIN 
if __name__ == "__main__":

    check_dataset()
    print_banner()

    start = time.time()

    model = YOLO("yolov8s.pt")   # downloads ~22MB pretrained weights automatically

    model.train(
        data     = DATA_YAML,
        epochs   = EPOCHS,
        imgsz    = IMG_SIZE,
        batch    = BATCH,
        project  = TEMP_PROJECT,
        name     = TEMP_NAME,
        device   = DEVICE,
        patience = 8,
        save     = True,
        plots    = True,
        verbose  = True,
        exist_ok = True,
    )

    elapsed = round((time.time() - start) / 60, 1)

    # Copy best.pt → model/best.pt and clean up
    temp_best = Path(TEMP_PROJECT) / TEMP_NAME / "weights" / "best.pt"
    plots_src = Path(TEMP_PROJECT) / TEMP_NAME

    # Also save training plots to model/plots/ for evaluate script
    plots_dest = Path(SAVE_DIR) / "plots"
    if plots_dest.exists():
        shutil.rmtree(plots_dest)
    shutil.copytree(str(plots_src), str(plots_dest))

    dest = save_model(temp_best)

    # Final evaluation
    print("\n  Running final evaluation...\n")
    trained = YOLO(str(dest))
    metrics  = trained.val(data=DATA_YAML, verbose=False)

    map50  = metrics.box.map50
    map95  = metrics.box.map
    prec   = metrics.box.mp
    recall = metrics.box.mr
    f1     = 2 * (prec * recall) / (prec + recall + 1e-9)

    print()
    print(" ╔══════════════════════════════════════════════════╗")
    print(" ║          Training Complete — Results             ║")
    print(" ╠══════════════════════════════════════════════════╣")
    print(f"║  Time taken  :  {elapsed} mins                           ")
    print(f"║  mAP@50      :  {map50:.4f}  ({round(map50*100,1)}%)     ")
    print(f"║  Precision   :  {prec:.4f}  ({round(prec*100,1)}%)       ")
    print(f"║  Recall      :  {recall:.4f}  ({round(recall*100,1)}%)   ")
    print(f"║  F1-Score    :  {f1:.4f}  ({round(f1*100,1)}%)           ")
    print(" ╠══════════════════════════════════════════════════╣")
    print()
