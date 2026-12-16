"""
YOLOv8 Best-Fit Training Suite — v3
====================================
Anti-Overfitting Measures Applied:
  • Early Stopping       — patience=5 (tighter, stops before memorization)
  • L2 Regularization    — weight_decay=0.0005 (penalizes large weights → ~0)
  • L1-style Sparsity    — dropout=0.0 (YOLO internal; augmentation handles sparsity)
  • Cosine LR Scheduler  — cos_lr=True (smoother convergence, avoids local minima)
  • Data Augmentation    — mosaic, mixup, flip, degrees (sampling regularization)
  • Label Smoothing      — label_smoothing=0.1 (soft targets, reduces overconfidence)
  • Warm-up Epochs       — warmup_epochs=3 (stable early training)
  • Image Size           — 640 for detection, 224 for classification
  • Best Weights         — always saves best.pt based on val metric, not last epoch
"""

import os
import sys
import csv
import json
import torch
from ultralytics import YOLO

BASE_DIR   = r"d:\probleam"
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR  = os.path.join(BASE_DIR, "trained_models")
METRICS_LOG = os.path.join(BASE_DIR, "training_metrics.json")


# ── Device Detection ──────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[✅ CUDA] Using GPU: {name}")
        return 0
    else:
        print("[⚠️  CPU] CUDA not detected — training on CPU (slower but works).")
        return "cpu"


# ── Best-Fit Hyperparameter Sets ─────────────────────────────────────────────

DETECTION_HYPERPARAMS = {
    # ── Regularization ────────────────────────────────
    "weight_decay":     0.0005,   # L2: penalizes large weights (prevents memorization)
    "dropout":          0.0,      # YOLO detection heads don't use dropout directly
    "label_smoothing":  0.1,      # Soft labels: reduces overconfident predictions
    # ── Learning Rate ────────────────────────────────
    "lr0":              0.01,     # Initial LR
    "lrf":              0.01,     # Final LR ratio (lr0 * lrf)
    "cos_lr":           True,     # Cosine annealing scheduler (smooth decay)
    "warmup_epochs":    3,        # Stable early phase before regularization kicks in
    # ── Early Stopping ────────────────────────────────
    "patience":         5,        # Stop if no val improvement for 5 consecutive epochs
    # ── Data Augmentation (Sampling Regularization) ──
    "degrees":          10.0,     # Random rotation ±10°
    "flipud":           0.1,      # Vertical flip prob (rare real-world scenario coverage)
    "fliplr":           0.5,      # Horizontal flip
    "mosaic":           1.0,      # Mosaic augmentation (4-image composite, major regularizer)
    "mixup":            0.1,      # MixUp augmentation (blends images, reduces overfit)
    "hsv_h":            0.015,    # HSV hue shift (color jitter)
    "hsv_s":            0.7,      # HSV saturation jitter
    "hsv_v":            0.4,      # HSV value jitter
    "translate":        0.1,      # Random translation
    "scale":            0.5,      # Random scale
    # ── Misc ─────────────────────────────────────────
    "save":             True,     # Save best.pt
    "exist_ok":         True,
    "verbose":          True,
    "plots":            True,     # Generate training curve plots
}

CLASSIFICATION_HYPERPARAMS = {
    # ── Regularization ────────────────────────────────
    "weight_decay":     0.0005,   # L2
    "dropout":          0.3,      # L1-style sparsity in classifier FC layers
    "label_smoothing":  0.1,
    # ── Learning Rate ────────────────────────────────
    "lr0":              0.001,    # Lower LR for classification fine-tuning
    "lrf":              0.01,
    "cos_lr":           True,
    "warmup_epochs":    3,
    # ── Early Stopping ────────────────────────────────
    "patience":         5,
    # ── Augmentation ─────────────────────────────────
    "degrees":          15.0,
    "flipud":           0.2,
    "fliplr":           0.5,
    "hsv_h":            0.015,
    "hsv_s":            0.7,
    "hsv_v":            0.4,
    # ── Misc ─────────────────────────────────────────
    "save":             True,
    "exist_ok":         True,
    "verbose":          True,
    "plots":            True,
}


# ── Detection Training ────────────────────────────────────────────────────────

def train_detection_models(device, epochs=30, img_size=640, batch_size=8):
    """
    Train all detection models with best-fit regularization.
    - epochs=30 (was 10) — more epochs needed, but early stopping at patience=5 prevents overfit
    - img_size=640 (was 320) — higher resolution = better feature extraction
    - batch_size=8 — reasonable for CPU; increase to 16+ on GPU
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    detection_tasks = [
        {
            "name":       "car_damage_yolo",
            "yaml":       os.path.join(DATASET_DIR, "car_damage_yolo", "dataset.yaml"),
            "model_size": "yolov8n.pt",
            "description": "Damage region localizer (detection)"
        },
        {
            "name":       "indian_vehicles",
            "yaml":       os.path.join(DATASET_DIR, "indian_vehicles", "dataset.yaml"),
            "model_size": "yolov8n.pt",
            "description": "Indian vehicle type detector"
        },
        {
            "name":       "numberplate",
            "yaml":       os.path.join(DATASET_DIR, "numberplate", "dataset.yaml"),
            "model_size": "yolov8n.pt",
            "description": "License plate localizer"
        },
    ]

    trained_summary = []

    for task in detection_tasks:
        print(f"\n{'='*60}")
        print(f"  YOLO DETECTION TRAINING: {task['name']}")
        print(f"  {task['description']}")
        print(f"  Config: {task['yaml']}")
        print(f"  Regularization: L2 weight_decay=0.0005 | patience=5 | cosine_lr | mixup")
        print(f"{'='*60}")

        if not os.path.exists(task["yaml"]):
            print(f"[SKIP] Config not found: {task['yaml']}")
            continue

        model       = YOLO(task["model_size"])
        project_dir = os.path.join(OUTPUT_DIR, task["name"])

        results = model.train(
            data    = task["yaml"],
            epochs  = epochs,
            imgsz   = img_size,
            batch   = batch_size,
            device  = device,
            project = project_dir,
            name    = "train_run",
            **DETECTION_HYPERPARAMS
        )

        # ── Post-training validation ──────────────────────────────────────────
        metrics = model.val()
        map50     = float(metrics.box.map50)
        map50_95  = float(metrics.box.map)
        precision = float(metrics.box.mp)
        recall    = float(metrics.box.mr)

        print(f"\n[{task['name']}] Validation Results:")
        print(f"  mAP@50     : {map50:.4f}")
        print(f"  mAP@50-95  : {map50_95:.4f}")
        print(f"  Precision  : {precision:.4f}")
        print(f"  Recall     : {recall:.4f}")

        # Overfitting check: if mAP50 is very high (>0.99), suspect overfitting
        if map50 > 0.99:
            print(f"  [⚠️  WARNING] mAP50={map50:.4f} — may be overfitting. Check val loss curve.")
        elif map50 > 0.80:
            print(f"  [✅ GOOD FIT] mAP50={map50:.4f} — well-generalized model.")
        else:
            print(f"  [ℹ️  INFO] mAP50={map50:.4f} — consider more data or epochs.")

        entry = {
            "task":      task["name"],
            "type":      "detection",
            "map50":     map50,
            "map50_95":  map50_95,
            "precision": precision,
            "recall":    recall,
            "weights":   os.path.join(project_dir, "train_run", "weights", "best.pt"),
            "fit_status": (
                "OVERFIT" if map50 > 0.99 else
                "GOOD_FIT" if map50 > 0.80 else
                "UNDERFIT"
            ),
        }
        trained_summary.append(entry)

    return trained_summary


# ── Classification Training ───────────────────────────────────────────────────

def train_classification_model(device, epochs=40, img_size=224, batch_size=16):
    """
    Train damage severity classifier with dropout (L1-style sparsity) + weight_decay (L2).
    - epochs=40 (was 10) — classification needs more epochs; early stopping at patience=5
    - dropout=0.3 — zeroes 30% of FC activations each pass (prevents co-adaptation = L1 effect)
    """
    cls_dataset_path = os.path.join(DATASET_DIR, "damage_severity_yolo")
    if not os.path.exists(cls_dataset_path):
        print(f"[SKIP] Classification dataset not found: {cls_dataset_path}")
        return None

    print(f"\n{'='*60}")
    print(f"  YOLO CLASSIFICATION TRAINING: damage_severity_yolo")
    print(f"  Classes: none / minor / moderate / severe")
    print(f"  Regularization: dropout=0.3 (L1-style) | L2 weight_decay | patience=5 | cosine_lr")
    print(f"{'='*60}")

    model       = YOLO("yolov8n-cls.pt")
    project_dir = os.path.join(OUTPUT_DIR, "damage_severity_yolo")

    results = model.train(
        data    = cls_dataset_path,
        epochs  = epochs,
        imgsz   = img_size,
        batch   = batch_size,
        device  = device,
        project = project_dir,
        name    = "train_run",
        **CLASSIFICATION_HYPERPARAMS
    )

    metrics  = model.val()
    top1_acc = float(metrics.top1)
    top5_acc = float(metrics.top5)

    print(f"\n[damage_severity_yolo] Validation Results:")
    print(f"  Top-1 Accuracy : {top1_acc:.4f}  ({top1_acc*100:.1f}%)")
    print(f"  Top-5 Accuracy : {top5_acc:.4f}  ({top5_acc*100:.1f}%)")

    if top1_acc > 0.99:
        print(f"  [⚠️  WARNING] Top1={top1_acc:.4f} — potential overfit. Check val loss.")
    elif top1_acc > 0.75:
        print(f"  [✅ GOOD FIT] Top1={top1_acc:.4f}")
    else:
        print(f"  [ℹ️  INFO] Top1={top1_acc:.4f} — consider more data.")

    return {
        "task":       "damage_severity_yolo",
        "type":       "classification",
        "top1_acc":   top1_acc,
        "top5_acc":   top5_acc,
        "weights":    os.path.join(project_dir, "train_run", "weights", "best.pt"),
        "fit_status": (
            "OVERFIT" if top1_acc > 0.99 else
            "GOOD_FIT" if top1_acc > 0.75 else
            "UNDERFIT"
        ),
    }


# ── Metrics Persistence ───────────────────────────────────────────────────────

def save_metrics(detection_summary, cls_summary):
    """Save training metrics to JSON for the diagnostics dashboard."""
    all_metrics = {
        "detection": detection_summary,
        "classification": cls_summary,
    }
    with open(METRICS_LOG, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n[📊 Metrics] Saved to {METRICS_LOG}")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = get_device()
    print("\n" + "="*60)
    print("  YOLOV8 BEST-FIT TRAINING SUITE")
    print("  Anti-Overfitting: L2(weight_decay) + dropout + early_stop + cosine_lr")
    print("="*60)

    # Detection models (30 epochs, early stop at patience=5)
    det_summary = train_detection_models(
        device=device,
        epochs=30,
        img_size=640,
        batch_size=8,
    )

    # Classification model (40 epochs, dropout=0.3, early stop)
    cls_summary = train_classification_model(
        device=device,
        epochs=40,
        img_size=224,
        batch_size=16,
    )

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  TRAINING COMPLETE — BEST-FIT SUMMARY")
    print("="*60)

    for item in det_summary:
        status = item.get("fit_status", "UNKNOWN")
        icon   = "✅" if status == "GOOD_FIT" else ("⚠️ " if status == "OVERFIT" else "ℹ️ ")
        print(f"  {icon} [{status}] {item['task']}")
        print(f"       mAP50={item['map50']:.4f} | P={item['precision']:.4f} | R={item['recall']:.4f}")
        print(f"       Weights: {item['weights']}")

    if cls_summary:
        status = cls_summary.get("fit_status", "UNKNOWN")
        icon   = "✅" if status == "GOOD_FIT" else ("⚠️ " if status == "OVERFIT" else "ℹ️ ")
        print(f"  {icon} [{status}] {cls_summary['task']}")
        print(f"       Top1={cls_summary['top1_acc']:.4f}")
        print(f"       Weights: {cls_summary['weights']}")

    # Persist metrics for UI diagnostics panel
    save_metrics(det_summary, cls_summary)
    print("\n[🏁 Done] Run `streamlit run app.py` to open the dashboard.")
