"""
Hard-Negative Fine-Tuning for Car Damage YOLO
===============================================
Fixes false-positive damage detections on humans, eyeglasses, rooms,
documents, and undamaged whole cars by adding empty-label negative samples
to dataset/car_damage_yolo and fine-tuning from train_v2/weights/best.pt.
"""
import os
import glob
import shutil
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

os.environ["YOLO_CONFIG_DIR"] = r"C:\Users\anshp\.gemini\antigravity\brain\f2ae2835-7786-4e71-a94f-af79c3ce2b45\scratch"
from ultralytics import YOLO

TRAIN_IMG_DIR = r"d:\probleam\dataset\car_damage_yolo\images\train"
TRAIN_LBL_DIR = r"d:\probleam\dataset\car_damage_yolo\labels\train"
VAL_IMG_DIR   = r"d:\probleam\dataset\car_damage_yolo\images\val"
VAL_LBL_DIR   = r"d:\probleam\dataset\car_damage_yolo\labels\val"
DATA_YAML     = r"d:\probleam\dataset\car_damage_yolo\dataset.yaml"

BASE_WEIGHTS  = r"d:\probleam\trained_models\car_damage_yolo\train_v2\weights\best.pt"
LIVE_WEIGHTS  = r"d:\probleam\trained_models\car_damage_yolo\train_run\weights\best.pt"
SELFIE_SS     = r"C:\Users\anshp\.gemini\antigravity\brain\f2ae2835-7786-4e71-a94f-af79c3ce2b45\.user_uploaded\media_1796419558798_ef9a734f.jpg"


def add_negative(img_pil: Image.Image, stem: str, img_dir: str, lbl_dir: str):
    out_img = os.path.join(img_dir, f"{stem}.jpg")
    out_lbl = os.path.join(lbl_dir, f"{stem}.txt")
    img_pil.convert("RGB").save(out_img, quality=92)
    with open(out_lbl, "w", encoding="utf-8") as f:
        f.write("")  # empty YOLO label = negative background image


def prepare_hard_negatives():
    # Remove any previous neg_hard_* files so re-runs stay clean/idempotent
    for d in (TRAIN_IMG_DIR, TRAIN_LBL_DIR, VAL_IMG_DIR, VAL_LBL_DIR):
        for old in glob.glob(os.path.join(d, "neg_hard_*")):
            os.remove(old)

    added_tr, added_va = 0, 0

    # 1. Undamaged "01-whole" cars
    whole_tr = sorted(glob.glob(r"d:\probleam\car demage\data1a\training\01-whole\*"))
    whole_va = sorted(glob.glob(r"d:\probleam\car demage\data1a\validation\01-whole\*"))
    random.Random(42).shuffle(whole_tr)
    random.Random(42).shuffle(whole_va)

    for i, p in enumerate(whole_tr[:12]):
        add_negative(Image.open(p), f"neg_hard_whole_{i}", TRAIN_IMG_DIR, TRAIN_LBL_DIR)
        added_tr += 1
    for i, p in enumerate(whole_va[:2]):
        add_negative(Image.open(p), f"neg_hard_whole_val_{i}", VAL_IMG_DIR, VAL_LBL_DIR)
        added_va += 1

    # 2. Non-vehicle Indian road / pedestrian scenes from IDD-20k-II
    coco = YOLO(r"d:\probleam\yolov8n.pt")
    idd_imgs = glob.glob(r"d:\probleam\idd-20k-II\idd20kII\leftImg8bit\train\**\*.jpg", recursive=True)
    random.Random(42).shuffle(idd_imgs)
    VEH_IDS = {1, 2, 3, 5, 7}
    idd_negs = []
    for p in idd_imgs[:220]:
        r = coco(p, verbose=False, conf=0.20)[0]
        cids = {int(b.cls) for b in r.boxes}
        if not cids.intersection(VEH_IDS) and (0 in cids or len(cids) == 0):
            idd_negs.append(p)
            if len(idd_negs) >= 12:
                break

    for i, p in enumerate(idd_negs[:10]):
        add_negative(Image.open(p), f"neg_hard_idd_{i}", TRAIN_IMG_DIR, TRAIN_LBL_DIR)
        added_tr += 1
    for i, p in enumerate(idd_negs[10:12]):
        add_negative(Image.open(p), f"neg_hard_idd_val_{i}", VAL_IMG_DIR, VAL_LBL_DIR)
        added_va += 1

    # 3. Clean human portrait cutout + augmented variants from uploaded selfie (aspect-preserving canvas)
    if os.path.exists(SELFIE_SS):
        ss = Image.open(SELFIE_SS).convert("RGB")
        crop_p = ss.crop((216, 42, 616, 152))
        portrait = Image.new("RGB", (416, 312), (255, 255, 255))
        portrait.paste(crop_p, (8, 100))
        variants = [
            ("orig",   portrait),
            ("flip",   portrait.transpose(Image.FLIP_LEFT_RIGHT)),
            ("bright", ImageEnhance.Brightness(portrait).enhance(1.20)),
            ("dark",   ImageEnhance.Brightness(portrait).enhance(0.80)),
            ("blur",   portrait.filter(ImageFilter.GaussianBlur(1.0))),
        ]
        for tag, var in variants:
            add_negative(var, f"neg_hard_human_{tag}", TRAIN_IMG_DIR, TRAIN_LBL_DIR)
            added_tr += 1
        add_negative(portrait.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.SMOOTH),
                     "neg_hard_human_val_0", VAL_IMG_DIR, VAL_LBL_DIR)
        added_va += 1

    # 4. RC document scan negative
    rc_path = r"d:\probleam\rc book.jpeg"
    if os.path.exists(rc_path):
        rc = Image.open(rc_path).convert("RGB")
        add_negative(rc, "neg_hard_rc_0", TRAIN_IMG_DIR, TRAIN_LBL_DIR)
        add_negative(rc.transpose(Image.ROTATE_180), "neg_hard_rc_1", TRAIN_IMG_DIR, TRAIN_LBL_DIR)
        added_tr += 2

    # Clear stale label caches
    for cache in glob.glob(r"d:\probleam\dataset\car_damage_yolo\labels\*.cache"):
        os.remove(cache)
        print(f"[CACHE] Removed {cache}")

    print(f"[DATA] Added {added_tr} train hard-negatives and {added_va} val hard-negatives.")
    return added_tr, added_va


def fine_tune_and_verify():
    prepare_hard_negatives()
    print("\n[TRAIN] Fine-tuning car_damage_yolo (freeze=10 backbone, explicit SGD lr0=0.0005, 5 epochs, imgsz=416)...")
    model = YOLO(BASE_WEIGHTS)
    results = model.train(
        data=DATA_YAML,
        epochs=5,
        imgsz=416,
        batch=8,
        optimizer="SGD",
        lr0=0.0005,
        lrf=0.1,
        momentum=0.937,
        cos_lr=True,
        warmup_epochs=0.5,
        patience=5,
        freeze=10,
        mosaic=0.4,
        mixup=0.0,
        fliplr=0.5,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        cache="ram",
        project=r"d:\probleam\trained_models\car_damage_yolo",
        name="train_v3_neg_hardened",
        exist_ok=True,
        verbose=True,
    )

    new_best = r"d:\probleam\trained_models\car_damage_yolo\train_v3_neg_hardened\weights\best.pt"
    new_last = r"d:\probleam\trained_models\car_damage_yolo\train_v3_neg_hardened\weights\last.pt"
    chosen = new_best if os.path.exists(new_best) else new_last

    # Verify BEFORE/AFTER on human portrait crop AND real car damage
    m_base = YOLO(BASE_WEIGHTS)
    m_new = YOLO(chosen)
    ss = Image.open(SELFIE_SS).convert("RGB")
    crop_p = ss.crop((216, 42, 616, 152))
    portrait_canvas = Image.new("RGB", (416, 312), (255, 255, 255))
    portrait_canvas.paste(crop_p, (8, 100))
    portrait = np.array(portrait_canvas)
    car_dmg = np.array(Image.open(r"d:\probleam\damages .jpeg").convert("RGB"))

    r_human_base = m_base(portrait, verbose=False, conf=0.10)[0]
    r_human_new  = m_new(portrait, verbose=False, conf=0.10)[0]

    # Crop primary car ROI just like app.py Stage 2->3 does
    coco = YOLO(r"d:\probleam\yolov8n.pt")
    car_boxes = coco(car_dmg, verbose=False, classes=[2, 3, 5, 7])[0].boxes
    if len(car_boxes) > 0:
        bx = [int(x) for x in car_boxes[0].xyxy[0].tolist()]
        H, W = car_dmg.shape[:2]
        pw, ph = int((bx[2] - bx[0]) * 0.08), int((bx[3] - bx[1]) * 0.08)
        car_roi = car_dmg[max(0, bx[1] - ph):min(H, bx[3] + ph), max(0, bx[0] - pw):min(W, bx[2] + pw)]
    else:
        car_roi = car_dmg

    r_car_new = m_new(car_roi, verbose=False, conf=0.06)[0]
    val_map50 = float(results.results_dict.get("metrics/mAP50(B)", 0.0)) if hasattr(results, "results_dict") else 0.0

    print("\n[VERIFY] Before vs After check:")
    print(f"  Human BEFORE (@0.10): {[(m_base.names[int(b.cls)], round(float(b.conf),3)) for b in r_human_base.boxes]}")
    print(f"  Human AFTER  (@0.10): {[(m_new.names[int(b.cls)], round(float(b.conf),3)) for b in r_human_new.boxes]}")
    print(f"  Real car ROI (@0.06): {[(m_new.names[int(b.cls)], round(float(b.conf),3)) for b in r_car_new.boxes]}")
    print(f"  Val mAP@50: {val_map50:.4f}")

    # Safety promotion gate: only replace live weights if real car ROI recall & val mAP stay healthy
    if len(r_car_new.boxes) >= 1 and val_map50 >= 0.14 and len(r_human_new.boxes) <= len(r_human_base.boxes):
        shutil.copy(chosen, LIVE_WEIGHTS)
        print(f"\n[DEPLOYED] Promoted hardened weights -> {LIVE_WEIGHTS}")
    else:
        print("\n[SAFEGUARD] Kept existing baseline weights (safety promotion check not met).")


if __name__ == "__main__":
    fine_tune_and_verify()
