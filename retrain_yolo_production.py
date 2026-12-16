"""
YOLO Damage Detection — Dataset Augmentation + Proper Retraining Script
=======================================================================
Problems identified by audit:
  - Car Damage: Only 47 train images / 82 total annotated boxes across 7 classes
  - Classes 0 (door), 1 (broken), 2 (wheel) have ZERO val instances
  - Only 10 epochs trained → completely underfit (val_cls_loss still 3.92)
  - Indian Vehicles: 620/130 images, only 10 epochs → recall 0.17

Strategy:
  1. Augment existing damage images synthetically (flip, crop, brightness) 
     to expand 47 → ~300 training examples before retraining
  2. Retrain car_damage YOLO with 100 epochs, heavy augmentation,
     raised cls weight for the classification failure mode
  3. Retrain indian_vehicles YOLO with 100 epochs, cosine LR, early stopping
  4. Log per-class AP for each val run
"""

import os
import sys
import glob
import shutil
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter

DAMAGE_IMG_TRAIN = r"d:\probleam\dataset\car_damage_yolo\images\train"
DAMAGE_LBL_TRAIN = r"d:\probleam\dataset\car_damage_yolo\labels\train"
DAMAGE_IMG_VAL   = r"d:\probleam\dataset\car_damage_yolo\images\val"
DAMAGE_LBL_VAL   = r"d:\probleam\dataset\car_damage_yolo\labels\val"
DAMAGE_YAML      = r"d:\probleam\dataset\car_damage_yolo\dataset.yaml"
VEHICLE_YAML     = r"d:\probleam\dataset\indian_vehicles\dataset.yaml"

AUG_IMG_TRAIN    = os.path.join(DAMAGE_IMG_TRAIN, "..")
SAVE_MODEL_DMG   = r"d:\probleam\trained_models\car_damage_yolo\train_v2"
SAVE_MODEL_VEH   = r"d:\probleam\trained_models\indian_vehicles\train_v2"

print("=" * 68)
print("  STEP 1: Counting current dataset & diagnosing shortfall")
print("=" * 68)

train_imgs = glob.glob(os.path.join(DAMAGE_IMG_TRAIN, "*.JPEG"))
val_imgs   = glob.glob(os.path.join(DAMAGE_IMG_VAL, "*.JPEG"))
print(f"  Damage train images : {len(train_imgs)}")
print(f"  Damage val images   : {len(val_imgs)}")

import collections
train_labels = glob.glob(os.path.join(DAMAGE_LBL_TRAIN, "*.txt"))
val_labels   = glob.glob(os.path.join(DAMAGE_LBL_VAL, "*.txt"))
train_counts = collections.Counter()
val_counts   = collections.Counter()
for f in train_labels:
    with open(f) as fh:
        for line in fh:
            p = line.strip().split()
            if p: train_counts[int(p[0])] += 1
for f in val_labels:
    with open(f) as fh:
        for line in fh:
            p = line.strip().split()
            if p: val_counts[int(p[0])] += 1

cls_names = {0:'door_damage',1:'body_broken',2:'wheel_damage',3:'body_dent',4:'glass_broken',5:'lights_damage',6:'body_scratch'}
print("\n  Current instance counts:")
for idx in sorted(cls_names.keys()):
    tc = train_counts.get(idx, 0)
    vc = val_counts.get(idx, 0)
    flag = "🚨 CRITICAL" if (tc < 10 or vc == 0) else ("⚠️  LOW" if tc < 20 else "✅ OK")
    print(f"    Class {idx} ({cls_names[idx]:15s}): train={tc:3d} val={vc:3d} {flag}")

print("\n" + "=" * 68)
print("  STEP 2: Synthetic Augmentation (expand underrepresented images)")
print("=" * 68)

AUG_SUFFIX = "_aug"
aug_count = 0

def augment_image_and_label(img_path, lbl_path, out_img_dir, out_lbl_dir, aug_id):
    """
    Generates 4 augmented copies of each image+label pair:
      a) Horizontal flip (bboxes mirrored)
      b) Brightness boost (+30%)
      c) Crop + pad (simulate zoom)
      d) Gaussian blur (simulate motion blur)
    Labels are preserved exactly via YOLO-normalized coordinate transforms.
    """
    img = cv2.imread(img_path)
    if img is None:
        return 0
    h, w = img.shape[:2]
    
    with open(lbl_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    
    base = os.path.splitext(os.path.basename(img_path))[0]
    generated = 0
    
    # Augmentation (a): Horizontal flip
    img_flip = cv2.flip(img, 1)
    flipped_lines = []
    for line in lines:
        parts = line.split()
        cls_id = parts[0]
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        flipped_lines.append(f"{cls_id} {1.0-cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    aug_name = f"{base}{AUG_SUFFIX}{aug_id}a"
    cv2.imwrite(os.path.join(out_img_dir, aug_name + ".jpg"), img_flip)
    with open(os.path.join(out_lbl_dir, aug_name + ".txt"), "w") as f:
        f.write("\n".join(flipped_lines))
    generated += 1
    
    # Augmentation (b): Brightness
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    bright = ImageEnhance.Brightness(pil_img).enhance(np.random.uniform(0.6, 1.5))
    aug_name = f"{base}{AUG_SUFFIX}{aug_id}b"
    bright.save(os.path.join(out_img_dir, aug_name + ".jpg"))
    with open(os.path.join(out_lbl_dir, aug_name + ".txt"), "w") as f:
        f.write("\n".join(lines))  # bbox unchanged
    generated += 1
    
    # Augmentation (c): Center crop 80% + resize back
    crop_h, crop_w = int(h * 0.8), int(w * 0.8)
    y_start = (h - crop_h) // 2
    x_start = (w - crop_w) // 2
    cropped = img[y_start:y_start+crop_h, x_start:x_start+crop_w]
    resized = cv2.resize(cropped, (w, h))
    crop_lines = []
    for line in lines:
        parts = line.split()
        cls_id = parts[0]
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        # Adjust coords to cropped region
        cx_new = (cx * w - x_start) / crop_w
        cy_new = (cy * h - y_start) / crop_h
        bw_new = bw * w / crop_w
        bh_new = bh * h / crop_h
        # Clip to valid range
        if 0 < cx_new < 1 and 0 < cy_new < 1:
            bw_new = min(bw_new, 1.0)
            bh_new = min(bh_new, 1.0)
            crop_lines.append(f"{cls_id} {cx_new:.6f} {cy_new:.6f} {bw_new:.6f} {bh_new:.6f}")
    if crop_lines:
        aug_name = f"{base}{AUG_SUFFIX}{aug_id}c"
        cv2.imwrite(os.path.join(out_img_dir, aug_name + ".jpg"), resized)
        with open(os.path.join(out_lbl_dir, aug_name + ".txt"), "w") as f:
            f.write("\n".join(crop_lines))
        generated += 1
    
    # Augmentation (d): Gaussian blur
    blur_k = np.random.choice([3, 5])
    blurred = cv2.GaussianBlur(img, (blur_k, blur_k), 0)
    aug_name = f"{base}{AUG_SUFFIX}{aug_id}d"
    cv2.imwrite(os.path.join(out_img_dir, aug_name + ".jpg"), blurred)
    with open(os.path.join(out_lbl_dir, aug_name + ".txt"), "w") as f:
        f.write("\n".join(lines))
    generated += 1
    
    return generated

# Run augmentation on train set
print(f"  Running 4× synthetic augmentation on {len(train_imgs)} training images...")
for i, img_path in enumerate(train_imgs):
    base = os.path.splitext(os.path.basename(img_path))[0]
    lbl_path = os.path.join(DAMAGE_LBL_TRAIN, base + ".txt")
    if os.path.exists(lbl_path):
        n = augment_image_and_label(img_path, lbl_path, DAMAGE_IMG_TRAIN, DAMAGE_LBL_TRAIN, i)
        aug_count += n

# Re-count after augmentation
new_train = glob.glob(os.path.join(DAMAGE_IMG_TRAIN, "*.JPEG")) + \
            glob.glob(os.path.join(DAMAGE_IMG_TRAIN, "*.jpg"))
print(f"  Augmentation complete: {len(train_imgs)} → {len(new_train)} training images (+{aug_count} synthetic)")

# Delete YOLO label caches so it re-scans
for cache in glob.glob(os.path.join(r"d:\probleam\dataset\car_damage_yolo\labels", "*.cache")):
    os.remove(cache)
    print(f"  Deleted stale cache: {cache}")

print("\n" + "=" * 68)
print("  STEP 3: Retraining Car Damage YOLO (100 epochs, cosine LR)")
print("=" * 68)

try:
    from ultralytics import YOLO
    import yaml
    
    model_dmg = YOLO("yolov8s.pt")  # fresh COCO-pretrained backbone
    
    print("  Training config:")
    print("    Backbone: YOLOv8s (COCO pretrained)")
    print("    Epochs: 100 with patience=20 early stopping")
    print("    Augmentation: mosaic=1.0, mixup=0.1, degrees=12, hsv_s=0.7")
    print("    cls weight = 1.5 (raised from 0.5 — classification is the failure mode)")
    print("    batch=8 (stable for CPU)")
    
    results_dmg = model_dmg.train(
        data=DAMAGE_YAML,
        epochs=100,
        patience=20,
        imgsz=640,
        batch=8,
        mosaic=1.0,
        mixup=0.1,
        degrees=12.0,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        box=7.5,
        cls=1.5,    # raised: classification is the dominant failure
        dfl=1.5,
        cos_lr=True,
        val=True,
        save_period=10,
        project=r"d:\probleam\trained_models\car_damage_yolo",
        name="train_v2",
        exist_ok=True,
        verbose=True,
    )
    
    print("\n  --- Car Damage Per-Class AP (final model) ---")
    metrics = model_dmg.val(data=DAMAGE_YAML, conf=0.25, iou=0.5, verbose=False)
    for idx, ap in enumerate(metrics.box.ap50):
        cname = model_dmg.names.get(idx, f"Class {idx}")
        nt = metrics.box.nt_per_class[idx] if hasattr(metrics.box, 'nt_per_class') else "N/A"
        p_val = float(metrics.box.p[idx]) if hasattr(metrics.box, 'p') and len(metrics.box.p) > idx else 0
        r_val = float(metrics.box.r[idx]) if hasattr(metrics.box, 'r') and len(metrics.box.r) > idx else 0
        print(f"    Class {idx} ({cname:18s}): AP@50={ap:.4f} | P={p_val:.3f} | R={r_val:.3f} | Val Instances={nt}")
    
    print(f"\n  Overall mAP@50    : {metrics.box.map50:.4f}")
    print(f"  Overall mAP@50-95 : {metrics.box.map:.4f}")
    print(f"  Overall Precision : {float(metrics.box.mp):.4f}")
    print(f"  Overall Recall    : {float(metrics.box.mr):.4f}")
    
    # Save new best model to standard path
    best_w = os.path.join(r"d:\probleam\trained_models\car_damage_yolo\train_v2\weights", "best.pt")
    if os.path.exists(best_w):
        shutil.copy(best_w, r"d:\probleam\trained_models\car_damage_yolo\train_run\weights\best.pt")
        print(f"\n  ✅ Updated best.pt saved to standard model path.")
    
except Exception as e:
    print(f"  Car Damage Training Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 68)
print("  STEP 4: Retraining Indian Vehicles YOLO (100 epochs, cosine LR)")
print("=" * 68)

try:
    from ultralytics import YOLO
    
    model_veh = YOLO("yolov8s.pt")
    
    print("  Training config:")
    print("    Backbone: YOLOv8s (COCO pretrained)")
    print("    Dataset: 620 train / 130 val images | 10 classes")
    print("    Epochs: 100 with patience=20 early stopping")
    
    results_veh = model_veh.train(
        data=VEHICLE_YAML,
        epochs=100,
        patience=20,
        imgsz=640,
        batch=8,
        mosaic=1.0,
        mixup=0.05,
        degrees=8.0,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        box=7.5,
        cls=0.8,   # slightly raised — 10 classes, classification still a challenge
        dfl=1.5,
        cos_lr=True,
        val=True,
        save_period=10,
        project=r"d:\probleam\trained_models\indian_vehicles",
        name="train_v2",
        exist_ok=True,
        verbose=True,
    )
    
    print("\n  --- Indian Vehicles Per-Class AP (final model) ---")
    metrics_v = model_veh.val(data=VEHICLE_YAML, conf=0.25, iou=0.5, verbose=False)
    for idx, ap in enumerate(metrics_v.box.ap50):
        cname = model_veh.names.get(idx, f"Class {idx}")
        print(f"    Class {idx} ({cname:16s}): AP@50={ap:.4f}")
    
    print(f"\n  Overall mAP@50    : {metrics_v.box.map50:.4f}")
    print(f"  Overall mAP@50-95 : {metrics_v.box.map:.4f}")
    print(f"  Overall Precision : {float(metrics_v.box.mp):.4f}")
    print(f"  Overall Recall    : {float(metrics_v.box.mr):.4f}")
    
    best_w_v = os.path.join(r"d:\probleam\trained_models\indian_vehicles\train_v2\weights", "best.pt")
    if os.path.exists(best_w_v):
        shutil.copy(best_w_v, r"d:\probleam\trained_models\indian_vehicles\train_run\weights\best.pt")
        print(f"\n  ✅ Updated indian_vehicles best.pt saved.")
    
except Exception as e:
    print(f"  Indian Vehicles Training Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 68)
print("  ✅ RETRAIN COMPLETE — restart Streamlit to load updated weights")
print("=" * 68)
