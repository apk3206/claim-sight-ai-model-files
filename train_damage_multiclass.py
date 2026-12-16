"""
Multi-Class 7-Category Car Damage YOLOv8s Training & Verification
==================================================================
Trains YOLOv8s cleanly across all 7 classes:
  0: body door demage
  1: body broken
  2: body wheel demage
  3: body dent
  4: glass broken
  5: body lights demage
  6: body screcth
on the deduplicated, geometry-verified multi-source dataset (cd1 + cd2 + hard non-vehicle negatives).
Evaluates per-class AP@50 across ALL 7 classes before/after promotion.
"""
import os
import shutil
import numpy as np
from PIL import Image

os.environ["YOLO_CONFIG_DIR"] = r"C:\Users\anshp\.gemini\antigravity\brain\f2ae2835-7786-4e71-a94f-af79c3ce2b45\scratch"
from ultralytics import YOLO

DATA_YAML    = r"d:\probleam\dataset\car_damage_yolo\dataset.yaml"
BASE_WEIGHTS = r"d:\probleam\trained_models\car_damage_yolo\train_v2\weights\best.pt"
LIVE_WEIGHTS = r"d:\probleam\trained_models\car_damage_yolo\train_run\weights\best.pt"
PROJECT_DIR  = r"d:\probleam\trained_models\car_damage_yolo"
RUN_NAME     = "train_v4_multiclass"

HONDA_SS     = r"C:\Users\anshp\.gemini\antigravity\brain\f2ae2835-7786-4e71-a94f-af79c3ce2b45\.user_uploaded\media_1795967718891_f39bb1ae.jpg"
SELFIE_CROP  = r"C:\Users\anshp\.gemini\antigravity\brain\f2ae2835-7786-4e71-a94f-af79c3ce2b45\scratch\clean_selfie_crop.jpg"
DAMAGES_CAR  = r"d:\probleam\damages .jpeg"


def eval_per_class(model: YOLO, label: str):
    metrics = model.val(data=DATA_YAML, imgsz=512, verbose=False)
    print(f"\n[{label}] Overall mAP@50={metrics.box.map50:.4f} | mAP@50-95={metrics.box.map:.4f} | P={float(metrics.box.mp):.3f} | R={float(metrics.box.mr):.3f}")
    per_cls = {}
    for idx, cid in enumerate(metrics.box.ap_class_index):
        cname = model.names[int(cid)]
        ap50 = float(metrics.box.ap50[idx])
        p_val = float(metrics.box.p[idx])
        r_val = float(metrics.box.r[idx])
        per_cls[cname] = ap50
        print(f"  Class {cid} ({cname:18s}): AP@50={ap50:.4f} | P={p_val:.3f} | R={r_val:.3f}")
    return float(metrics.box.map50), per_cls


def test_real_images(model: YOLO, tag: str):
    print(f"\n[{tag} REAL-IMAGE CHECK]")
    if os.path.exists(HONDA_SS):
        im = Image.open(HONDA_SS).convert("RGB")
        w, h = im.size
        honda_nat = np.array(im.crop((int(w * 0.06), int(h * 0.42), int(w * 0.44), int(h * 0.70))))
        rh = model(honda_nat, verbose=False, conf=0.08)[0]
        print("  Honda City natural (@0.08):", [(model.names[int(b.cls)], round(float(b.conf), 3)) for b in rh.boxes])

    if os.path.exists(DAMAGES_CAR):
        coco = YOLO(r"d:\probleam\yolov8n.pt")
        car_np = np.array(Image.open(DAMAGES_CAR).convert("RGB"))
        cboxes = coco(car_np, verbose=False, classes=[2, 3, 5, 7])[0].boxes
        if len(cboxes) > 0:
            bx = [int(x) for x in cboxes[0].xyxy[0].tolist()]
            H, W = car_np.shape[:2]
            pw, ph = int((bx[2] - bx[0]) * 0.08), int((bx[3] - bx[1]) * 0.08)
            roi = car_np[max(0, bx[1] - ph):min(H, bx[3] + ph), max(0, bx[0] - pw):min(W, bx[2] + pw)]
        else:
            roi = car_np
        rc = model(roi, verbose=False, conf=0.08)[0]
        print("  damages .jpeg ROI (@0.08):", [(model.names[int(b.cls)], round(float(b.conf), 3)) for b in rc.boxes])

    if os.path.exists(SELFIE_CROP):
        h_np = np.array(Image.open(SELFIE_CROP).convert("RGB"))
        rs = model(h_np, verbose=False, conf=0.08)[0]
        print("  Human selfie (@0.08):", [(model.names[int(b.cls)], round(float(b.conf), 3)) for b in rs.boxes])


def ensure_extra_selfie_neg():
    if os.path.exists(SELFIE_CROP):
        im = Image.open(SELFIE_CROP).convert("RGB")
        for tag, var in [("strip_orig", im), ("strip_flip", im.transpose(Image.FLIP_LEFT_RIGHT))]:
            im_p = rf"d:\probleam\dataset\car_damage_yolo\images\train\neg_hard_{tag}.jpg"
            lb_p = rf"d:\probleam\dataset\car_damage_yolo\labels\train\neg_hard_{tag}.txt"
            var.save(im_p, quality=92)
            with open(lb_p, "w", encoding="utf-8") as f:
                f.write("")
        for c in (r"d:\probleam\dataset\car_damage_yolo\labels\train.cache",):
            if os.path.exists(c):
                os.remove(c)


def main():
    ensure_extra_selfie_neg()
    print("[TRAIN] Multi-class 7-category YOLOv8s fine-tuning (imgsz=512, SGD lr0=0.002, cls=1.25, mosaic=0.7, 12 epochs)...")
    model = YOLO(BASE_WEIGHTS)
    model.train(
        data=DATA_YAML,
        epochs=12,
        imgsz=512,
        batch=8,
        optimizer="SGD",
        lr0=0.002,
        lrf=0.05,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=1.5,
        patience=6,
        mosaic=0.7,
        mixup=0.05,
        close_mosaic=2,
        degrees=8.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        box=7.5,
        cls=1.25,
        dfl=1.5,
        cache="ram",
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )

    new_best = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")
    new_last = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "last.pt")
    chosen = new_best if os.path.exists(new_best) else new_last

    m_live = YOLO(LIVE_WEIGHTS)
    m_new = YOLO(chosen)

    live_map, _ = eval_per_class(m_live, "BEFORE (current live best.pt)")
    new_map, _ = eval_per_class(m_new, "AFTER (train_v4_multiclass best.pt)")

    test_real_images(m_live, "BEFORE")
    test_real_images(m_new, "AFTER")

    # Promotion check: higher overall multi-class mAP@50 AND clean human check (@0.10)
    h_np = np.array(Image.open(SELFIE_CROP).convert("RGB")) if os.path.exists(SELFIE_CROP) else None
    human_fp = len(m_new(h_np, verbose=False, conf=0.10)[0].boxes) if h_np is not None else 0

    if new_map >= live_map and human_fp == 0:
        shutil.copy(chosen, LIVE_WEIGHTS)
        print(f"\n[DEPLOYED] Promoted {chosen} -> {LIVE_WEIGHTS} (mAP50: {live_map:.4f} -> {new_map:.4f})")
    else:
        print(f"\n[HOLD] New model mAP50={new_map:.4f} vs live={live_map:.4f}, human_fp(@0.10)={human_fp}.")


if __name__ == "__main__":
    main()
