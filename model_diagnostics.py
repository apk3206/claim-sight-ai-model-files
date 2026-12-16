"""
Model Diagnostics & Best-Fit Monitor
======================================
Utility module for analyzing model training curves, detecting overfitting,
visualizing dataset distributions, and computing RAG retrieval quality.
"""

import os
import json
import csv
import numpy as np
from pathlib import Path

BASE_DIR     = r"d:\probleam"
MODELS_DIR   = os.path.join(BASE_DIR, "trained_models")
METRICS_FILE = os.path.join(BASE_DIR, "training_metrics.json")


# ── Training Curve Analysis ───────────────────────────────────────────────────

def load_yolo_training_curves(model_name: str) -> dict | None:
    """
    Load YOLO results.csv and extract train/val loss curves.
    Returns dict with epoch, train_loss, val_loss arrays.
    """
    results_path = os.path.join(MODELS_DIR, model_name, "train_run", "results.csv")
    if not os.path.exists(results_path):
        return None

    epochs     = []
    train_loss = []
    val_loss   = []

    with open(results_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ep = int(float(row.get("epoch", 0)))
                # Detection task columns
                tl = (
                    float(row.get("train/box_loss", 0) or 0)
                    + float(row.get("train/cls_loss", 0) or 0)
                    + float(row.get("train/dfl_loss", 0) or 0)
                )
                vl = (
                    float(row.get("val/box_loss", 0) or 0)
                    + float(row.get("val/cls_loss", 0) or 0)
                    + float(row.get("val/dfl_loss", 0) or 0)
                )
                # Classification fallback
                if tl == 0:
                    tl = float(row.get("train/loss", 0) or 0)
                    vl = float(row.get("val/loss",   0) or 0)

                epochs.append(ep)
                train_loss.append(tl)
                val_loss.append(vl)
            except (ValueError, KeyError):
                continue

    if not epochs:
        return None

    return {
        "model":      model_name,
        "epochs":     epochs,
        "train_loss": train_loss,
        "val_loss":   val_loss,
    }


def detect_overfit_status(train_loss: list, val_loss: list) -> dict:
    """
    Analyze train vs val loss curves to detect overfitting.

    Heuristics:
      - OVERFIT:    val_loss rising while train_loss falling (divergence)
      - GOOD_FIT:   both losses declining, small gap
      - UNDERFIT:   both losses high and not converging
      - CONVERGED:  both losses stable and close
    """
    if len(train_loss) < 3:
        return {"status": "INSUFFICIENT_DATA", "details": "Need at least 3 epochs"}

    train_arr = np.array(train_loss)
    val_arr   = np.array(val_loss)

    # Trend of last 30% of epochs
    n_tail    = max(3, len(train_arr) // 3)
    train_tail = train_arr[-n_tail:]
    val_tail   = val_arr[-n_tail:]

    train_trend = np.polyfit(range(n_tail), train_tail, 1)[0]  # slope
    val_trend   = np.polyfit(range(n_tail), val_tail, 1)[0]

    final_gap   = float(val_arr[-1] - train_arr[-1])
    rel_gap     = final_gap / (train_arr[-1] + 1e-9)

    status   = "UNKNOWN"
    details  = []

    if val_trend > 0 and train_trend < 0:
        status = "OVERFIT"
        details.append(f"Val loss increasing (+{val_trend:.4f}/epoch) while train loss decreasing")
        details.append(f"Gap: val={val_arr[-1]:.4f}, train={train_arr[-1]:.4f} (ratio={rel_gap:.2f})")
    elif rel_gap > 0.5:
        status = "OVERFIT"
        details.append(f"Large train/val gap (ratio={rel_gap:.2f}) — model memorizing training data")
    elif train_trend < -0.001 and val_trend < -0.001:
        if rel_gap < 0.15:
            status = "GOOD_FIT"
            details.append(f"Both losses declining, small gap (ratio={rel_gap:.2f})")
        else:
            status = "FITTING"
            details.append(f"Still converging — val gap moderate (ratio={rel_gap:.2f})")
    elif abs(train_trend) < 0.001 and abs(val_trend) < 0.001:
        status = "CONVERGED" if rel_gap < 0.2 else "OVERFIT_STABLE"
        details.append(f"Training converged. Gap ratio={rel_gap:.2f}")
    elif train_arr[-1] > 2.0 and val_arr[-1] > 2.0:
        status = "UNDERFIT"
        details.append("Both losses remain high — needs more epochs or data")
    else:
        status = "GOOD_FIT"
        details.append(f"Stable training. Val loss={val_arr[-1]:.4f}")

    return {
        "status":       status,
        "final_train":  float(train_arr[-1]),
        "final_val":    float(val_arr[-1]),
        "gap_ratio":    round(rel_gap, 4),
        "train_trend":  round(float(train_trend), 6),
        "val_trend":    round(float(val_trend), 6),
        "details":      " | ".join(details),
        "early_stop_epoch": _find_early_stop_epoch(val_loss),
    }


def _find_early_stop_epoch(val_loss: list, patience: int = 5) -> int | None:
    """
    Find the epoch where early stopping would have fired.
    Returns None if training completed without triggering.
    """
    best_val  = float("inf")
    no_improv = 0
    for ep, vl in enumerate(val_loss):
        if vl < best_val - 1e-6:
            best_val  = vl
            no_improv = 0
        else:
            no_improv += 1
        if no_improv >= patience:
            return ep
    return None


# ── Dataset Distribution ──────────────────────────────────────────────────────

def analyze_dataset_distribution(dataset_path: str) -> dict:
    """
    Count images per class in a YOLO dataset directory.
    Detects class imbalance (which causes biased overfitting to majority classes).
    """
    if not os.path.exists(dataset_path):
        return {"error": f"Path not found: {dataset_path}"}

    distribution = {}
    for split in ["train", "val", "test"]:
        split_path = os.path.join(dataset_path, split)
        if not os.path.exists(split_path):
            continue
        class_counts = {}
        for cls_dir in os.listdir(split_path):
            cls_path = os.path.join(split_path, cls_dir)
            if os.path.isdir(cls_path):
                count = len([
                    f for f in os.listdir(cls_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])
                class_counts[cls_dir] = count
        distribution[split] = class_counts

    # Imbalance ratio
    all_counts = [v for split in distribution.values() for v in split.values()]
    if all_counts:
        max_c, min_c = max(all_counts), max(1, min(all_counts))
        imbalance_ratio = max_c / min_c
        distribution["imbalance_ratio"] = round(imbalance_ratio, 2)
        distribution["imbalance_status"] = (
            "SEVERE" if imbalance_ratio > 10 else
            "MODERATE" if imbalance_ratio > 3 else
            "BALANCED"
        )

    return distribution


# ── Full Diagnostics Report ───────────────────────────────────────────────────

def generate_diagnostics_report() -> dict:
    """
    Generate a full diagnostics report for all trained models.
    Returns dict suitable for rendering in the Streamlit dashboard.
    """
    report = {"models": {}, "datasets": {}}

    model_names = ["car_damage_yolo", "damage_severity_yolo", "numberplate", "indian_vehicles"]
    for name in model_names:
        curves = load_yolo_training_curves(name)
        if curves:
            status = detect_overfit_status(curves["train_loss"], curves["val_loss"])
            report["models"][name] = {
                "curves": curves,
                "status": status,
            }
        else:
            report["models"][name] = {"curves": None, "status": {"status": "NOT_TRAINED"}}

    # Dataset distributions
    dataset_base = os.path.join(BASE_DIR, "dataset")
    for ds in ["damage_severity_yolo", "car_damage_yolo", "numberplate"]:
        ds_path = os.path.join(dataset_base, ds)
        report["datasets"][ds] = analyze_dataset_distribution(ds_path)

    # Load saved metrics if available
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE) as f:
            report["training_metrics"] = json.load(f)

    return report


if __name__ == "__main__":
    print("=" * 60)
    print("  MODEL DIAGNOSTICS & BEST-FIT ANALYSIS")
    print("=" * 60)

    rep = generate_diagnostics_report()

    for model_name, info in rep["models"].items():
        st = info["status"]
        print(f"\n[{model_name}]")
        print(f"  Status      : {st.get('status', 'N/A')}")
        if st.get("final_train"):
            print(f"  Train Loss  : {st['final_train']:.4f}")
            print(f"  Val Loss    : {st['final_val']:.4f}")
            print(f"  Gap Ratio   : {st['gap_ratio']:.4f}")
            print(f"  Details     : {st.get('details', '')}")
            es = st.get("early_stop_epoch")
            if es:
                print(f"  Early Stop  : Fired at epoch {es}")

    for ds_name, dist in rep["datasets"].items():
        imb = dist.get("imbalance_status", "N/A")
        ratio = dist.get("imbalance_ratio", "N/A")
        print(f"\n[Dataset: {ds_name}] Imbalance={imb} (ratio={ratio})")
        for split, counts in dist.items():
            if isinstance(counts, dict):
                print(f"  {split}: {counts}")
