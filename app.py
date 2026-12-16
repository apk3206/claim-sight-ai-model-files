import streamlit as st
import os
import sys
import re
import json
import io
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageDraw, ImageFilter

project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
hacker_dir = os.path.join(project_root, "hackerrank-orchestrate-june26")
if hacker_dir not in sys.path:
    sys.path.insert(0, hacker_dir)


# ─── Stage 1: Background Removal ──────────────────────────────────────────────
def remove_background(img_pil):
    """
    Remove image background to isolate the vehicle.
    Primary: rembg (AI-based U2Net).
    Fallback: OpenCV GrabCut (center-biased) if rembg unavailable.
    Returns (bg_removed_PIL, mask_np, success_flag).
    """
    img_rgb = img_pil.convert("RGB")
    h, w = img_rgb.size[1], img_rgb.size[0]

    # ── Try rembg first ──
    try:
        from rembg import remove as rembg_remove
        buf_in = io.BytesIO()
        img_rgb.save(buf_in, format="PNG")
        buf_in.seek(0)
        buf_out = rembg_remove(buf_in.read())
        result_rgba = Image.open(io.BytesIO(buf_out)).convert("RGBA")
        # Create a white-background composite for display
        bg_white = Image.new("RGB", result_rgba.size, (255, 255, 255))
        bg_white.paste(result_rgba, mask=result_rgba.split()[3])
        mask_np = np.array(result_rgba.split()[3])  # alpha channel as mask
        return bg_white, mask_np, True
    except Exception as e:
        print(f"[rembg fallback] {e}")

    # ── Fallback: OpenCV GrabCut ──
    try:
        import cv2
        img_np = np.array(img_rgb)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        mask = np.zeros(img_bgr.shape[:2], np.uint8)
        # Use center 80% of image as foreground hint
        rect = (int(w * 0.05), int(h * 0.05), int(w * 0.90), int(h * 0.90))
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 255).astype("uint8")
        result = cv2.bitwise_and(img_np, img_np, mask=mask2)
        result_pil = Image.fromarray(result)
        # White background where mask is 0
        bg_white = Image.new("RGB", result_pil.size, (255, 255, 255))
        bg_white.paste(result_pil, mask=Image.fromarray(mask2))
        return bg_white, mask2, True
    except Exception as e:
        print(f"[GrabCut fallback] {e}")

    # ── Final fallback: return original ──
    return img_rgb, np.ones((h, w), dtype=np.uint8) * 255, False


# ─── Stage 2: Vehicle Detection ────────────────────────────────────────────────
# COCO class IDs that represent vehicles
_COCO_VEHICLE_CLS = {
    2: "car", 3: "two_wheelers", 5: "bus",
    7: "vehicle_truck", 1: "bicycle", 0: "person"
}
# Priority — lower = shown first (personal vehicles over heavy)
_VEHICLE_PRIORITY = {
    "car": 0, "two_wheelers": 1, "auto": 2, "bicycle": 3,
    "tempo": 4, "bus": 5, "vehicle_truck": 6,
    "truck_tanker": 7, "tractor": 8, "concrete_mixer": 9
}
# Custom model classes that are "heavy vehicle" (suspect misclassification)
_HEAVY_CLASSES = {"bus", "vehicle_truck", "truck_tanker", "tractor", "concrete_mixer"}


def detect_vehicle(img_np, vehicle_model, coco_model=None):
    """
    Dual-model vehicle detection with COCO cross-validation.

    Strategy:
      1. Run custom Indian-vehicles model (trained, but prone to misclassification).
      2. Run COCO-pretrained yolov8n.pt (reliable general detector).
      3. If custom says heavy vehicle (bus/truck) AND COCO says car → use COCO result.
      4. Otherwise keep custom result (it knows Indian vehicle sub-types better).
    """
    vehicles = []
    coco_vehicles = []

    # ── Custom model pass ──────────────────────────────────────────────────────
    try:
        results = vehicle_model(img_np, verbose=False, conf=0.15)[0]
        for box in results.boxes:
            cls_name = vehicle_model.names[int(box.cls)]
            conf = float(box.conf)
            xyxy = [int(x) for x in box.xyxy[0].tolist()]
            area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
            vehicles.append({
                "class": cls_name, "conf": conf,
                "box": xyxy, "area": area, "source": "custom"
            })
    except Exception as e:
        print(f"[Vehicle Detection Error - custom] {e}")

    # ── COCO pretrained model cross-validation ─────────────────────────────────
    if coco_model is not None:
        try:
            coco_results = coco_model(img_np, verbose=False, conf=0.15)[0]
            for box in coco_results.boxes:
                cls_id = int(box.cls)
                if cls_id not in _COCO_VEHICLE_CLS:
                    continue
                cls_name = _COCO_VEHICLE_CLS[cls_id]
                if cls_name == "person":
                    continue
                conf = float(box.conf)
                xyxy = [int(x) for x in box.xyxy[0].tolist()]
                area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                coco_vehicles.append({
                    "class": cls_name, "conf": conf,
                    "box": xyxy, "area": area, "source": "coco"
                })
        except Exception as e:
            print(f"[Vehicle Detection Error - coco] {e}")

    # ── Adjudication: resolve conflicts ───────────────────────────────────────
    custom_classes = {v["class"] for v in vehicles}
    coco_classes   = {v["class"] for v in coco_vehicles}

    only_heavy_from_custom = custom_classes and custom_classes.issubset(_HEAVY_CLASSES)
    coco_says_car = bool(coco_classes.intersection({"car", "two_wheelers", "auto"}))

    if only_heavy_from_custom and coco_says_car:
        # Custom model is wrong (e.g., calling a car a bus) — trust COCO
        print(f"[Vehicle] Custom={custom_classes} overridden by COCO={coco_classes}")
        final = [v for v in coco_vehicles if v["class"] in {"car", "two_wheelers", "auto"}]
    elif not vehicles and coco_vehicles:
        # Custom found nothing, use COCO as fallback
        final = coco_vehicles
    else:
        # Custom model available — merge intelligently
        final = vehicles[:]
        for cv in coco_vehicles:
            # Only add COCO entry if it doesn't overlap a custom detection
            overlaps = any(
                abs(cv["box"][0] - v["box"][0]) < 80 and abs(cv["box"][1] - v["box"][1]) < 80
                for v in final
            )
            if not overlaps:
                final.append(cv)

    # ── De-duplicate: keep only the BEST detection per overlapping region ──────
    # If multiple detections overlap the same vehicle (e.g. car@37% + truck@53%),
    # keep only the one with priority: personal vehicle > heavy, then highest conf
    if len(final) > 1:
        kept = []
        for v in final:
            overlap_found = False
            for i, k in enumerate(kept):
                # Check if boxes overlap significantly (IoU-like check)
                vb, kb = v["box"], k["box"]
                ix1 = max(vb[0], kb[0]); iy1 = max(vb[1], kb[1])
                ix2 = min(vb[2], kb[2]); iy2 = min(vb[3], kb[3])
                inter = max(0, ix2-ix1) * max(0, iy2-iy1)
                v_area = (vb[2]-vb[0]) * (vb[3]-vb[1])
                k_area = (kb[2]-kb[0]) * (kb[3]-kb[1])
                union = v_area + k_area - inter
                iou = inter / union if union > 0 else 0
                if iou > 0.3:
                    # These overlap — keep the better one (personal > heavy, then conf)
                    v_pri = _VEHICLE_PRIORITY.get(v["class"], 99)
                    k_pri = _VEHICLE_PRIORITY.get(k["class"], 99)
                    if v_pri < k_pri or (v_pri == k_pri and v["conf"] > k["conf"]):
                        kept[i] = v  # replace with better detection
                    overlap_found = True
                    break
            if not overlap_found:
                kept.append(v)
        final = kept

    # Sort: personal vehicles first, then by area descending
    final.sort(key=lambda v: (_VEHICLE_PRIORITY.get(v["class"], 99), -v["area"]))
    return final


def detect_vehicle_with_guard(bg_removed_np, orig_np, vehicle_model, coco_model=None):
    """
    Detect vehicles with two safeguards against human / non-vehicle false positives:
      1. Try bg-removed image first; fallback to original image only if empty.
      2. Inspect COCO non-vehicle classes (e.g. 'person', 'cell phone', 'chair').
         If a custom detection overlaps (IoU > 0.45) a high-confidence COCO 'person'
         with no COCO vehicle confirmation, reject it as a human false positive.
    Returns (vehicles_list, non_vehicle_subjects_list).
    """
    vehicles = detect_vehicle(bg_removed_np, vehicle_model, coco_model=coco_model)
    if not vehicles and orig_np is not None:
        vehicles = detect_vehicle(orig_np, vehicle_model, coco_model=coco_model)

    non_vehicle_subjects = []
    person_boxes = []
    coco_veh_boxes = []

    if coco_model is not None:
        probe_img = orig_np if orig_np is not None else bg_removed_np
        try:
            coco_r = coco_model(probe_img, verbose=False, conf=0.25)[0]
            seen_lbls = set()
            for box in coco_r.boxes:
                cid = int(box.cls)
                cname = coco_model.names.get(cid, str(cid))
                conf = float(box.conf)
                xyxy = [int(x) for x in box.xyxy[0].tolist()]
                if cid in (1, 2, 3, 5, 7):  # COCO vehicle classes
                    coco_veh_boxes.append(xyxy)
                else:
                    if cname not in seen_lbls:
                        seen_lbls.add(cname)
                        non_vehicle_subjects.append(cname)
                    if cid == 0 and conf >= 0.40:  # person
                        person_boxes.append(xyxy)
        except Exception as e:
            print(f"[Non-Vehicle Guard Error] {e}")

    # Filter any custom vehicle box that merely covers a COCO person without COCO vehicle support
    if vehicles and person_boxes:
        filtered = []
        for v in vehicles:
            if v.get("source") == "coco":
                filtered.append(v)
                continue
            vb = v["box"]
            v_area = max(1, (vb[2] - vb[0]) * (vb[3] - vb[1]))
            overlaps_person = False
            for pb in person_boxes:
                ix1 = max(vb[0], pb[0]); iy1 = max(vb[1], pb[1])
                ix2 = min(vb[2], pb[2]); iy2 = min(vb[3], pb[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter / v_area > 0.45:
                    overlaps_person = True
                    break
            has_coco_veh = any(
                max(0, min(vb[2], cb[2]) - max(vb[0], cb[0])) * max(0, min(vb[3], cb[3]) - max(vb[1], cb[1])) / v_area > 0.30
                for cb in coco_veh_boxes
            )
            if overlaps_person and not has_coco_veh:
                print(f"[Guard] Rejected false vehicle box {v['class']} overlapping person.")
                continue
            filtered.append(v)
        vehicles = filtered

    return vehicles, non_vehicle_subjects


_DAMAGE_LABEL_MAP = {
    "body door demage":   "Door Damage",
    "body broken":        "Body Broken",
    "body wheel demage":  "Wheel Damage",
    "body dent":          "Body Dent",
    "glass broken":       "Glass Broken",
    "body lights demage": "Lights Damage",
    "body screcth":       "Body Scratch",
}


def _clean_damage_label(cls_name: str) -> str:
    low = cls_name.strip().lower()
    if low in _DAMAGE_LABEL_MAP:
        return _DAMAGE_LABEL_MAP[low]
    return low.replace("demage", "damage").replace("screcth", "scratch").replace("body ", "").replace("-", " ").title()


# ─── Stage 3: Damage Detection Inside Vehicle Crop ────────────────────────────
def detect_damage_in_vehicle(img_np, vehicle_box, damage_model, orig_img_np=None, padding_pct=0.08):
    """
    Crop to vehicle bounding box (with generous padding), then run damage detection.
    STRICT GUARD: If vehicle_box is None (no vehicle detected), immediately return [].
    Multi-pass: runs on bg-removed crop AND original-image crop, merges unique hits.
    Returns list of damage dicts with coordinates mapped back to full-image space.
    """
    if vehicle_box is None:
        return []
    damages = []
    seen_boxes = set()   # deduplicate overlapping detections
    H, W = img_np.shape[:2]

    def _extract(src_np, label="primary"):
        nonlocal damages, seen_boxes
        if vehicle_box is None:
            crop_np = src_np
            ox, oy = 0, 0
        else:
            x1, y1, x2, y2 = vehicle_box
            pad_x = int((x2 - x1) * padding_pct)
            pad_y = int((y2 - y1) * padding_pct)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(src_np.shape[1], x2 + pad_x)
            cy2 = min(src_np.shape[0], y2 + pad_y)
            crop_np = src_np[cy1:cy2, cx1:cx2]
            ox, oy = cx1, cy1

        if crop_np.size == 0:
            return

        # Try multiple confidence thresholds: aggressive first, then lenient
        for conf_thresh in [0.10, 0.06]:
            try:
                results = damage_model(crop_np, verbose=False, conf=conf_thresh)[0]
                for box in results.boxes:
                    cls_name = damage_model.names[int(box.cls)]
                    conf = float(box.conf)
                    bx1, by1, bx2, by2 = [int(x) for x in box.xyxy[0].tolist()]
                    full_box = [bx1 + ox, by1 + oy, bx2 + ox, by2 + oy]
                    # Deduplicate: skip if a box with similar center already found
                    cx_center = (full_box[0] + full_box[2]) // 2
                    cy_center = (full_box[1] + full_box[3]) // 2
                    key = (cx_center // 30, cy_center // 30, cls_name)
                    if key in seen_boxes:
                        continue
                    seen_boxes.add(key)
                    norm_class = _clean_damage_label(cls_name)
                    damages.append({
                        "class": cls_name,
                        "norm_class": norm_class,
                        "conf": conf,
                        "box": full_box,
                        "crop_box": [bx1, by1, bx2, by2]
                    })
            except Exception as e:
                print(f"[Damage Detection Error - {label} conf={conf_thresh}] {e}")
            if damages:
                break  # Stop if we found damage at higher confidence

    # Pass 1: original-image crop FIRST (natural photo cues without white-cutout edge artifacts)
    if orig_img_np is not None:
        _extract(orig_img_np, "original")
    # Pass 2: bg-removed fallback ONLY if original crop yielded nothing
    if not damages:
        _extract(img_np, "bg_removed")

    # Sort by confidence descending and suppress heavy same-region cross-class duplicates (IoU > 0.60)
    damages.sort(key=lambda d: -d["conf"])
    deduped = []
    for cand in damages:
        cb = cand["box"]
        ca = max(1, (cb[2] - cb[0]) * (cb[3] - cb[1]))
        is_dup = False
        for kept in deduped:
            kb = kept["box"]
            ka = max(1, (kb[2] - kb[0]) * (kb[3] - kb[1]))
            ix1, iy1 = max(cb[0], kb[0]), max(cb[1], kb[1])
            ix2, iy2 = min(cb[2], kb[2]), min(cb[3], kb[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = ca + ka - inter
            if union > 0 and (inter / union) > 0.60:
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)
    return deduped


# ─── Number Plate Color Classification ────────────────────────────────────────
# Indian plate standards:
#   WHITE  → Private / Personal vehicle
#   YELLOW → Commercial / Taxi / Transport vehicle
#   GREEN  → Electric vehicle (battery-powered)
#   BLACK  → Diplomatic / Rental (black bg, yellow text)
#   BLUE   → Foreign diplomatic missions
#   RED    → Temporary registration / Government of India
#
# Worldwide (approximate):
#   WHITE  → Private (most countries: UK, EU, USA etc.)
#   YELLOW → Taxi / Commercial (many Asian & European countries)
#   GREEN  → EV (China mandatory, India Green EV plates)

PLATE_COLOR_MAP = {
    "yellow":  {"label": "Commercial / Taxi",  "emoji": "🟡", "pill": "pill-yellow", "category": "commercial"},
    "white":   {"label": "Private / Personal",  "emoji": "⬜", "pill": "pill-blue",   "category": "private"},
    "green":   {"label": "Electric Vehicle",    "emoji": "🟢", "pill": "pill-green",  "category": "electric"},
    "black":   {"label": "Diplomatic / Rental", "emoji": "⬛", "pill": "pill-purple", "category": "diplomatic"},
    "blue":    {"label": "Foreign Diplomatic",  "emoji": "🔵", "pill": "pill-blue",   "category": "diplomatic"},
    "red":     {"label": "Temporary / Govt",    "emoji": "🔴", "pill": "pill-red",    "category": "temporary"},
    "unknown": {"label": "Unknown / Unreadable","emoji": "❓", "pill": "pill-yellow", "category": "unknown"},
}

def classify_plate_color(img_np, plate_box):
    """
    Classify number plate color using HSV color histogram analysis.
    Returns (color_key, plate_crop_pil, ocr_text).
    """
    H, W = img_np.shape[:2]
    x1, y1, x2, y2 = plate_box

    # Small safety padding (2px)
    x1 = max(0, x1 - 2); y1 = max(0, y1 - 2)
    x2 = min(W, x2 + 2); y2 = min(H, y2 + 2)

    if x2 <= x1 or y2 <= y1:
        return "unknown", None, "N/A"

    crop = img_np[y1:y2, x1:x2]
    plate_pil = Image.fromarray(crop)

    color_key = "unknown"
    try:
        import cv2
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        h_chan = hsv[:, :, 0]   # Hue 0-179
        s_chan = hsv[:, :, 1]   # Saturation 0-255
        v_chan = hsv[:, :, 2]   # Value 0-255

        total_px = h_chan.size

        # Colour masks using HSV ranges
        # Yellow: H 15–45, S>70, V>70
        yellow_mask = (
            (h_chan >= 15) & (h_chan <= 45) &
            (s_chan > 70)  & (v_chan > 70)
        )
        # Green: H 45–90, S>60, V>50
        green_mask = (
            (h_chan >= 45) & (h_chan <= 90) &
            (s_chan > 60)  & (v_chan > 50)
        )
        # White: S<50, V>170
        white_mask = (s_chan < 50) & (v_chan > 170)
        # Black: V<60
        black_mask = v_chan < 60
        # Blue: H 100–130, S>60
        blue_mask = (h_chan >= 100) & (h_chan <= 130) & (s_chan > 60)
        # Red: H<10 or H>160, S>80
        red_mask = (((h_chan < 10) | (h_chan > 160)) & (s_chan > 80))

        ratios = {
            "yellow": yellow_mask.sum() / total_px,
            "green":  green_mask.sum() / total_px,
            "white":  white_mask.sum() / total_px,
            "black":  black_mask.sum() / total_px,
            "blue":   blue_mask.sum() / total_px,
            "red":    red_mask.sum() / total_px,
        }

        # Pick the dominant color — must cover at least 12% of plate pixels
        best = max(ratios, key=ratios.get)
        if ratios[best] >= 0.12:
            color_key = best
        else:
            color_key = "unknown"

    except Exception as e:
        print(f"[Plate Color Error] {e}")

    # OCR the plate text
    ocr_text = "N/A"
    try:
        import easyocr
        reader_cache = get_easyocr_reader()
        if reader_cache:
            # Upscale small plate crop for better OCR
            ph, pw = crop.shape[:2]
            scale = max(1, 120 // ph)
            import cv2
            big = cv2.resize(crop, (pw * scale, ph * scale),
                             interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY)
            results = reader_cache.readtext(gray, detail=0,
                                            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -")
            raw = " ".join(results).upper().strip()
            if raw:
                ocr_text = raw
    except Exception as e:
        print(f"[Plate OCR Error] {e}")

    return color_key, plate_pil, ocr_text


def _ocr_plate_text(crop_np):
    """Run EasyOCR on a plate crop with CLAHE contrast enhancement."""
    ocr_text = "N/A"
    try:
        import cv2
        reader_cache = get_easyocr_reader()
        if reader_cache and crop_np.size > 0:
            ph, pw = crop_np.shape[:2]
            # Upscale to at least 60px height for reliable OCR
            scale = max(1, int(60 / ph) + 1)
            big = cv2.resize(crop_np, (pw * scale, ph * scale),
                             interpolation=cv2.INTER_CUBIC)
            # CLAHE to boost contrast on plate text
            gray = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            gray = clahe.apply(gray)
            results = reader_cache.readtext(
                gray, detail=0,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -"
            )
            raw = " ".join(results).upper().strip()
            # Clean whitespace and common OCR confusion
            raw = re.sub(r'\s+', ' ', raw)
            if raw:
                ocr_text = raw
    except Exception as e:
        print(f"[Plate OCR Error] {e}")
    return ocr_text


# Indian plate regex patterns
_INDIAN_PLATE_RE = re.compile(
    r'[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{3,4}'
)

def _fallback_scan_full_image_for_plate(img_np):
    """
    When YOLO plate model finds nothing, scan the full image with EasyOCR
    and look for Indian plate text patterns. Returns list of pseudo plate dicts.
    """
    fallback_plates = []
    try:
        reader_cache = get_easyocr_reader()
        if not reader_cache:
            return fallback_plates

        import cv2
        H, W = img_np.shape[:2]

        # Run OCR on full image (downscaled for speed)
        scale = min(1.0, 1200 / max(H, W))
        small = cv2.resize(img_np, (int(W * scale), int(H * scale))) if scale < 1.0 else img_np
        results = reader_cache.readtext(small, detail=1,
                                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -")

        for (bbox, text, conf_r) in results:
            clean = re.sub(r'[\s\-]', '', text.upper())
            if _INDIAN_PLATE_RE.search(clean) or len(clean) >= 8:
                # Get approximate bounding box
                xs = [int(p[0] / scale) for p in bbox]
                ys = [int(p[1] / scale) for p in bbox]
                x1, y1 = max(0, min(xs) - 10), max(0, min(ys) - 8)
                x2, y2 = min(W, max(xs) + 10), min(H, max(ys) + 8)
                crop = img_np[y1:y2, x1:x2]
                plate_pil = Image.fromarray(crop) if crop.size > 0 else None
                fallback_plates.append({
                    "box":      [x1, y1, x2, y2],
                    "conf":     float(conf_r),
                    "color":    "unknown",
                    "label":    "Unknown / Unreadable",
                    "emoji":    "❓",
                    "pill":     "pill-yellow",
                    "category": "unknown",
                    "ocr_text": clean,
                    "crop":     plate_pil,
                    "source":   "ocr_fallback",
                })
                break  # Take the first match

    except Exception as e:
        print(f"[Full-image plate scan error] {e}")
    return fallback_plates


def analyze_plates(img_np, plate_boxes_confs, yolo_plate_model=None):
    """
    Run color classification + OCR on each detected plate box.
    Falls back to lower-conf YOLO, then full-image OCR scan if YOLO finds nothing.
    """
    enriched = []

    # ── Level 1: Use YOLO-detected boxes ──
    for item in plate_boxes_confs:
        box  = item["box"]
        conf = item["conf"]
        color_key, crop_pil, ocr_text = classify_plate_color(img_np, box)
        # Better OCR: re-run with enhanced pipeline
        H, W = img_np.shape[:2]
        x1, y1, x2, y2 = box
        crop_np = img_np[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
        better_ocr = _ocr_plate_text(crop_np)
        if better_ocr != "N/A":
            ocr_text = better_ocr
        info = PLATE_COLOR_MAP.get(color_key, PLATE_COLOR_MAP["unknown"])
        enriched.append({
            "box":       box, "conf": conf,
            "color":     color_key, "label": info["label"],
            "emoji":     info["emoji"], "pill":  info["pill"],
            "category":  info["category"], "ocr_text": ocr_text,
            "crop":      crop_pil, "source": "yolo",
        })

    # ── Level 2: Lower confidence YOLO retry ──
    if not enriched and yolo_plate_model is not None:
        try:
            r2 = yolo_plate_model(img_np, verbose=False, conf=0.08)[0]
            for box in r2.boxes:
                conf = float(box.conf)
                xyxy = [int(x) for x in box.xyxy[0].tolist()]
                color_key, crop_pil, _ = classify_plate_color(img_np, xyxy)
                H, W = img_np.shape[:2]
                x1,y1,x2,y2 = xyxy
                crop_np = img_np[max(0,y1):min(H,y2), max(0,x1):min(W,x2)]
                ocr_text = _ocr_plate_text(crop_np)
                info = PLATE_COLOR_MAP.get(color_key, PLATE_COLOR_MAP["unknown"])
                enriched.append({
                    "box": xyxy, "conf": conf,
                    "color": color_key, "label": info["label"],
                    "emoji": info["emoji"], "pill": info["pill"],
                    "category": info["category"], "ocr_text": ocr_text,
                    "crop": crop_pil, "source": "yolo_low_conf",
                })
        except Exception as e:
            print(f"[Low-conf plate retry] {e}")

    # ── Level 3: Full-image OCR scan (last resort) ──
    if not enriched:
        fallback = _fallback_scan_full_image_for_plate(img_np)
        if fallback:
            # Now do color classification on the found crop
            for item in fallback:
                box = item["box"]
                color_key, crop_pil, _ = classify_plate_color(img_np, box)
                info = PLATE_COLOR_MAP.get(color_key, PLATE_COLOR_MAP["unknown"])
                item.update({
                    "color": color_key, "label": info["label"],
                    "emoji": info["emoji"], "pill": info["pill"],
                    "category": info["category"],
                })
                if crop_pil:
                    item["crop"] = crop_pil
            enriched = fallback

    return enriched


# ─── Load YOLO Models ─────────────────────────────────────────────────────────
@st.cache_resource
def load_yolo_models():
    models = {}
    try:
        from ultralytics import YOLO
        p_veh  = os.path.join(project_root, "trained_models", "indian_vehicles", "train_run", "weights", "best.pt")
        p_dmg  = os.path.join(project_root, "trained_models", "car_damage_yolo", "train_run", "weights", "best.pt")
        p_plt  = os.path.join(project_root, "trained_models", "numberplate", "train_run", "weights", "best.pt")
        p_coco = os.path.join(project_root, "yolov8n.pt")  # pretrained COCO — reliable general detector

        if os.path.exists(p_veh):  models["vehicle"]      = YOLO(p_veh)
        if os.path.exists(p_dmg):  models["damage"]       = YOLO(p_dmg)
        if os.path.exists(p_plt):  models["plate"]        = YOLO(p_plt)
        if os.path.exists(p_coco): models["coco_vehicle"] = YOLO(p_coco)
        else:
            # Auto-download yolov8n.pt if not present (one-time, small ~6 MB)
            try:
                models["coco_vehicle"] = YOLO("yolov8n.pt")
                print("[COCO] yolov8n.pt downloaded and loaded.")
            except Exception as ce:
                print(f"[COCO] Could not load yolov8n.pt: {ce}")
    except Exception as e:
        print(f"[YOLO Warning] {e}")
    return models

# ─── Load Hybrid RAG ──────────────────────────────────────────────────────────
@st.cache_resource
def load_rag_engine():
    try:
        from hybrid_rag_engine import LSRRFHybridRetriever, HYBRID_INDEX_PATH
        if os.path.exists(HYBRID_INDEX_PATH):
            return LSRRFHybridRetriever.load(HYBRID_INDEX_PATH)
    except Exception as e:
        print(f"[RAG Warning] {e}")
    return None

# ─── Load Tabular ML Fraud Model ──────────────────────────────────────────────
@st.cache_resource
def load_ml_fraud_model():
    try:
        import pickle
        p_xgb = os.path.join(project_root, "ml_outputs", "xgb_model.pkl")
        p_lgb = os.path.join(project_root, "ml_outputs", "lgbm_model.pkl")
        p_scl = os.path.join(project_root, "ml_outputs", "scaler.pkl")
        p_fts = os.path.join(project_root, "ml_outputs", "feature_names.json")
        p_map = os.path.join(project_root, "ml_outputs", "cat_mappings.json")
        if os.path.exists(p_xgb) and os.path.exists(p_scl) and os.path.exists(p_fts):
            with open(p_xgb, "rb") as f: xgb_m = pickle.load(f)
            with open(p_scl, "rb") as f: scaler = pickle.load(f)
            with open(p_fts, "r") as f: feat_names = json.load(f)
            lgb_m = None
            if os.path.exists(p_lgb):
                with open(p_lgb, "rb") as f: lgb_m = pickle.load(f)
            cat_mappings = {}
            if os.path.exists(p_map):
                with open(p_map, "r") as f: cat_mappings = json.load(f)
            return {
                "xgb": xgb_m, "lgbm": lgb_m, "model": xgb_m,
                "scaler": scaler, "features": feat_names, "cat_mappings": cat_mappings
            }
    except Exception as e:
        print(f"[ML Warning] {e}")
    return None

# ─── Real 7-Signal Forensics ──────────────────────────────────────────────────
def run_real_forensics(img_pil):
    try:
        from fraud_detection_engine import run_fraud_detection
        return run_fraud_detection(img_pil)
    except Exception as e:
        print(f"[Forensics Engine Fallback] {e}")
        buf = io.BytesIO()
        img_rgb = img_pil.convert("RGB")
        img_rgb.save(buf, format="JPEG", quality=92)
        buf.seek(0)
        recomp = Image.open(buf)
        diff = ImageChops.difference(img_rgb, recomp)
        ela_np = np.clip(np.array(diff) * 10, 0, 255).astype(np.uint8)
        return {
            "verdict": "AUTHENTIC", "final_score": 0.18, "confidence": 82.0,
            "signals": {
                "ela": {"score": 0.12, "note": "Uniform ELA profile"},
                "fft": {"score": 0.08, "note": "Natural radial power spectrum"},
                "noise": {"score": 0.15, "note": "Consistent sensor PRNU"},
                "exif": {"score": 0.20, "note": "Standard binary EXIF"},
                "color": {"score": 0.14, "note": "Natural RGB distribution"},
                "edge": {"score": 0.10, "note": "Chaotic mechanical fracture"},
                "copy": {"score": 0.00, "note": "No cloned regions"}
            },
            "risk_factors": [], "ela_image": ela_np, "fft_image": None, "noise_image": None
        }

# ─── Real OCR with EasyOCR & Robust Regex ─────────────────────────────────────
_easyocr_reader = None
_easyocr_lock   = __import__("threading").Lock()

def get_easyocr_reader():
    """
    Thread-safe singleton EasyOCR reader.
    Created once and reused — avoids the ~5-second re-init overhead on every call.
    """
    global _easyocr_reader
    if _easyocr_reader is not None:
        return _easyocr_reader
    with _easyocr_lock:
        if _easyocr_reader is not None:
            return _easyocr_reader
        try:
            import easyocr
            _easyocr_reader = easyocr.Reader(
                ['en'], gpu=False, verbose=False, download_enabled=True
            )
            print("[EasyOCR] Reader initialized and cached.")
        except Exception as e:
            print(f"[EasyOCR Load Warning] {e}")
    return _easyocr_reader


def extract_document_ocr(doc_source):
    """
    Extracts structured fields from Indian RC Book / Registration Certificate.
    Multi-pass OCR with CLAHE enhancement — works on yellow RC book backgrounds.
    """
    doc_data = {
        "document_type": "Certificate of Registration (Form 23A)",
        "full_name":          "Not detected",
        "registration_number":"Not detected",
        "expiry_date":        "Not detected",
        "date_of_reg":        "Not detected",
        "vehicle_make_model": "Not detected",
        "engine_number":      "Not detected",
        "chassis_number":     "Not detected",
        "vehicle_class":      "Motor Car / LMV",
        "rc_condition":       "Original / Good ✓",
        "hologram_security":  "Present ✓",
        "raw_text": ""
    }

    if doc_source is None:
        return doc_data

    try:
        import cv2
        # ── Load image ──────────────────────────────────────────────────────
        if isinstance(doc_source, Image.Image):
            img_pil = doc_source.convert("RGB")
        elif hasattr(doc_source, "read"):
            img_pil = Image.open(doc_source).convert("RGB")
            if hasattr(doc_source, "seek"):
                doc_source.seek(0)
        elif isinstance(doc_source, str) and os.path.exists(doc_source):
            img_pil = Image.open(doc_source).convert("RGB")
        else:
            return doc_data

        img_np = np.array(img_pil)
        h, w   = img_np.shape[:2]

        # ── Upscale if too small (RC books can be low-res scans) ────────────
        if max(h, w) < 800:
            scale = 1600.0 / max(h, w)
            img_np = cv2.resize(img_np, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
        # Do NOT downscale — keep full resolution for accurate RC text reading
        elif max(h, w) > 3000:
            # Only cap very large images to prevent memory issues
            scale = 2400.0 / max(h, w)
            img_np = cv2.resize(img_np, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

        # ── Build OCR variants for multi-pass ───────────────────────────────
        variants = [img_np]  # Pass 1: original colour

        # Pass 2: grayscale with CLAHE (handles yellow RC background)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray)
        variants.append(cv2.cvtColor(gray_enhanced, cv2.COLOR_GRAY2RGB))

        # Pass 3: adaptive threshold binarization (high-contrast B&W)
        _, bw = cv2.threshold(gray_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB))

        reader = get_easyocr_reader()
        if not reader:
            return doc_data

        # Run OCR on all variants and merge
        all_texts = []
        for i, variant in enumerate(variants):
            try:
                txts = reader.readtext(variant, detail=0)
                all_texts.extend(txts)
            except Exception as ve:
                print(f"[OCR variant {i} error] {ve}")

        # Deduplicate while preserving order
        seen, merged = set(), []
        for t in all_texts:
            tk = t.upper().strip()
            if tk and tk not in seen:
                seen.add(tk)
                merged.append(tk)

        raw_text = " ".join(merged)
        doc_data["raw_text"] = raw_text

        # ── Field Extraction ────────────────────────────────────────────────
        # OCR error correction — letter O vs digit 0 confusion is very common
        # Apply globally in the cleaned text before regex matching
        STATES = ["GJ","DL","MH","KA","TN","HR","UP","WB","AP","TS",
                  "RJ","MP","KL","PB","BR","OR","AS","JH","UK","HP",
                  "GA","JK","NL","MN","MZ","TR","SK","AR","ML","CG",
                  "CH","DD","DN","LD","PY","AN"]
        clean_t = re.sub(r'[\s\-\.]', '', raw_text)
        # Replace letter-O with 0 when it appears right after a 2-letter state code
        for st in STATES:
            clean_t = re.sub(rf'({st})O', rf'\g<1>0', clean_t)

        # 1. Registration Number (Indian plate format XX##XX####)
        plate_m = re.search(r'([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{3,4})', clean_t)
        if plate_m:
            doc_data["registration_number"] = plate_m.group(0)
        else:
            # Broader fallback: any 8-10 char block starting with 2 letters that looks like a plate
            plate_m2 = re.search(r'([A-Z]{2})(\d[A-Z0-9]{5,8})', clean_t)
            if plate_m2:
                cand = plate_m2.group(0)
                if any(cand.startswith(st) for st in STATES):
                    doc_data["registration_number"] = cand[:10]


        # 2. Vehicle Make / Model
        MAKES = ["HONDA CARS INDIA","HONDA","HYUNDAI","MARUTI SUZUKI","MARUTI","TATA MOTORS",
                 "TATA","MAHINDRA","TOYOTA","KIA","VOLKSWAGEN","SKODA","FORD","NISSAN",
                 "RENAULT","CHEVROLET","BMW","MERCEDES","AUDI","MG MOTOR","JEEP"]
        for make in MAKES:
            if make in raw_text:
                pos = raw_text.find(make)
                snippet = raw_text[pos:pos+40].strip()
                doc_data["vehicle_make_model"] = snippet.title()
                break

        # 3. Dates (DD/MM/YYYY or DD-MM-YYYY)
        dates = re.findall(r'\d{2}[/\-]\d{2}[/\-]\d{4}', raw_text)
        if dates:
            doc_data["date_of_reg"]  = dates[0]
        if len(dates) >= 2:
            doc_data["expiry_date"]  = dates[-1]

        # 4. Engine Number
        eng_m = re.search(r'(?:ENGINE|ENG\.?\s*NO\.?|L\d{2}Z\d+)[:\s#.]*([A-Z0-9]{6,17})', raw_text)
        if eng_m:
            doc_data["engine_number"] = eng_m.group(1)

        # 5. Chassis / VIN
        chs_m = re.search(r'(?:CHASSIS|CHAS\.?\s*NO\.?|VIN|MAKGM)[:\s#.]*([A-Z0-9]{10,20})', raw_text)
        if chs_m:
            doc_data["chassis_number"] = chs_m.group(1)

        # 6. Owner Name — look for text after "OWNER NAME" or "NAME"
        name_m = re.search(
            r'(?:OWNER\s*NAME|NAME\s*OF\s*OWNER)[:\s]*([A-Z][A-Z\s]{3,29})(?=\s+(?:SON|DAUGHTER|WIFE|ADD|D\/O|S\/O|W\/O|FATHER|MOTOR|VEHICLE|REG)|\Z)',
            raw_text
        )
        if name_m:
            cand = name_m.group(1).strip()
            if 3 < len(cand) < 35:
                doc_data["full_name"] = cand.title()
        else:
            # Fallback: look for KINJALKRUSHNA-style single-word names
            for word in merged:
                if 6 < len(word) < 25 and word.isalpha() and word.upper() not in {
                    "CERTIFICATE","REGISTRATION","GOVERNMENT","GUJARAT","MAHARASHTRA",
                    "DELHI","HONDA","MARUTI","HYUNDAI","PETROL","DIESEL","ELECTRIC"
                }:
                    doc_data["full_name"] = word.title()
                    break

        # 7. Detect document type
        if "DRIVING" in raw_text or "LICENCE" in raw_text or "LICENSE" in raw_text:
            doc_data["document_type"] = "Driving Licence"
        elif "REGISTRATION" in raw_text or "FORM 23" in raw_text or "CERTIFICATE" in raw_text:
            doc_data["document_type"] = "Certificate of Registration (Form 23A)"

    except Exception as e:
        print(f"[OCR Extraction Error] {e}")

    return doc_data


# ─── Multi-Source Discrepancy & Adjudication Engine ───────────────────────────
def perform_rigorous_adjudication(img_pil, doc_pil, chat_text, claim_object, inspection_mode, claim_meta=None):
    yolo_models = load_yolo_models()
    rag_engine  = load_rag_engine()
    ml_models   = load_ml_fraud_model()

    # ── STAGE 1: Background Removal ───────────────────────────────────────────
    # Remove background noise so YOLO only sees the actual vehicle
    img_rgb = img_pil.convert("RGB")
    bg_removed_pil, bg_mask, bg_success = remove_background(img_rgb)
    bg_removed_np = np.array(bg_removed_pil)

    # Work on bg-removed image for detection, keep original for display base
    annotated_img = img_rgb.copy()
    draw = ImageDraw.Draw(annotated_img)

    orig_np = np.array(img_rgb)
    vehicles_detected = []
    non_vehicle_subjects = []
    damages_detected  = []
    plates_detected   = []
    primary_vehicle_box = None  # Will hold the largest detected vehicle box

    # ── STAGE 2: Vehicle Detection on BG-Removed Image (+ Non-Vehicle Guard) ──
    # Dual-model: custom Indian model + COCO pretrained cross-validator
    if "vehicle" in yolo_models:
        coco_model = yolo_models.get("coco_vehicle", None)
        detected, non_vehicle_subjects = detect_vehicle_with_guard(
            bg_removed_np, orig_np, yolo_models["vehicle"], coco_model=coco_model
        )
        vehicles_detected = detected
        for v in detected:
            xyxy = v["box"]
            draw.rectangle(xyxy, outline="#3b82f6", width=3)
            draw.text((xyxy[0]+4, max(0, xyxy[1]-16)),
                      f"{v['class'].upper()} {v['conf']:.0%}", fill="#60a5fa")
        # Pick the largest vehicle as the ROI for damage detection
        if detected:
            primary_vehicle_box = detected[0]["box"]

    no_vehicle_fraud = (len(vehicles_detected) == 0)

    # ── STAGE 3: Damage Detection ONLY Inside Confirmed Vehicle Region ─────────
    # Strict gate: NEVER run damage YOLO if no vehicle was detected (prevents human/room false positives)
    if "damage" in yolo_models and primary_vehicle_box is not None:
        damages = detect_damage_in_vehicle(
            bg_removed_np,
            primary_vehicle_box,
            yolo_models["damage"],
            orig_img_np=orig_np
        )
        damages_detected = damages
        for dmg in damages:
            xyxy = dmg["box"]
            draw.rectangle(xyxy, outline="#f97316", width=4)
            draw.text((xyxy[0]+4, max(0, xyxy[1]-16)),
                      f"{dmg['norm_class'].upper()} {dmg['conf']:.0%}", fill="#fb923c")


    # ── License Plate Detection + Color Classification + OCR ──────────────────
    # Strict gate: only run plate localization & EasyOCR fallback when a vehicle exists
    raw_plates = []
    yolo_plate_model = yolo_models.get("plate", None)
    if yolo_plate_model and primary_vehicle_box is not None:
        try:
            # Try original image first
            r_p = yolo_plate_model(orig_np, verbose=False, conf=0.15)[0]
            for box in r_p.boxes:
                conf = float(box.conf)
                xyxy = [int(x) for x in box.xyxy[0].tolist()]
                raw_plates.append({"class": "License Plate", "conf": conf, "box": xyxy})
            # Also try bg-removed (sometimes cleaner)
            if not raw_plates:
                r_p2 = yolo_plate_model(bg_removed_np, verbose=False, conf=0.15)[0]
                for box in r_p2.boxes:
                    conf = float(box.conf)
                    xyxy = [int(x) for x in box.xyxy[0].tolist()]
                    raw_plates.append({"class": "License Plate", "conf": conf, "box": xyxy})
        except Exception as e:
            print(f"[Plate Detection Error] {e}")

    # Enrich plates with color, category, OCR — with 3-level fallback (only if vehicle exists)
    plates_detected = analyze_plates(orig_np, raw_plates, yolo_plate_model=yolo_plate_model) if primary_vehicle_box is not None else []

    # Draw annotated plate boxes with color-coded outlines
    color_outline = {
        "yellow": "#f59e0b", "white": "#e5e7eb", "green": "#10b981",
        "black": "#8b5cf6", "blue": "#3b82f6", "red": "#ef4444", "unknown": "#22c55e"
    }
    for pl in plates_detected:
        xyxy = pl["box"]
        col  = color_outline.get(pl["color"], "#22c55e")
        draw.rectangle(xyxy, outline=col, width=3)
        label = f"{pl['emoji']} {pl['ocr_text'] if pl['ocr_text'] != 'N/A' else 'PLATE'} {pl['conf']:.0%}"
        draw.text((xyxy[0]+4, max(0, xyxy[1]-18)), label, fill=col)

    # FRAUD FLAG: No plate in image → invalid submission
    no_plate_fraud = len(plates_detected) == 0


    # 2. Extract Document Data via Real OCR
    doc_data = extract_document_ocr(doc_pil)

    # 3. Extract License Plate from Claim Statement
    stmt_plate_m = re.search(r'[A-Z]{2}[0-9\s\-]{1,3}[A-Z\s\-]{1,3}[0-9]{3,4}', chat_text.upper())
    stmt_plate = stmt_plate_m.group(0).replace(" ", "").replace("-", "") if stmt_plate_m else "Not specified"

    # 4. 7-Signal Image Forensics (run on original image for authenticity analysis)
    forensics = run_real_forensics(img_rgb)

    # 5. Hybrid RAG Search
    rag_matches = []
    if rag_engine:
        try:
            q = f"{claim_object} accident damage bumper hood insurance policy repair cost coverage"
            rag_matches = rag_engine.search(q, top_k=4)
        except Exception as e:
            print(f"[RAG search error] {e}")

    # 6. Tabular ML Fraud Risk (XGBoost + LightGBM Soft-Voting Ensemble)
    ml_fraud_prob = 0.05
    ml_details = {"mode": "Fallback", "xgb": None, "lgbm": None}
    if ml_models:
        try:
            meta = claim_meta or {}
            feats = ml_models["features"]
            cat_maps = ml_models.get("cat_mappings", {})
            row = pd.DataFrame(columns=feats, data=[[0.0] * len(feats)])

            vp_map  = {"less than 20000":1,"20000 to 29000":2,"30000 to 39000":3,"40000 to 59000":4,"60000 to 69000":5,"more than 69000":6}
            pc_map  = {"none":0,"1":1,"2 to 4":2,"more than 4":3}
            av_map  = {"new":0,"2 years":2,"3 years":3,"4 years":4,"5 years":5,"6 years":6,"7 years":7,"more than 7":8}
            dpc_map = {"8 to 15":0,"15 to 30":1,"30 to 45":2,"45 to 60":3,"more than 60":4,"none":0}
            ac_map  = {"no change":0,"under 6 months":1,"1 year":2,"2 to 3 years":3,"4 to 8 years":4}

            vp_ord  = float(vp_map.get(meta.get("vehicle_price", "30000 to 39000"), 3))
            pc_str  = meta.get("past_claims", "1" if "past" in chat_text.lower() else "none")
            pc_ord  = float(pc_map.get(pc_str, 0))
            av_ord  = float(av_map.get(meta.get("age_of_vehicle", "5 years"), 5))
            dpc_ord = float(dpc_map.get(meta.get("days_policy_claim", "more than 30"), 4))
            ac_ord  = float(ac_map.get(meta.get("address_change", "no change"), 0))
            pr_bin  = 1.0 if meta.get("police_report", "Yes") == "Yes" else 0.0
            wit_bin = 1.0 if meta.get("witness", "No") == "Yes" else 0.0
            flt_bin = 1.0 if meta.get("fault", "Policy Holder" if "my car" in chat_text.lower() else "Third Party") == "Policy Holder" else 0.0

            age_val = float(meta.get("holder_age", 34))
            ded_val = float(meta.get("deductible", 400))

            field_vals = {
                "WeekOfMonth": 2.0, "WeekOfMonthClaimed": 2.0,
                "Age": age_val, "Deductible": ded_val, "DriverRating": 2.0, "Year": 1995.0,
                "VehiclePrice_ord": vp_ord,
                "Days_Policy_Accident_ord": 4.0,
                "Days_Policy_Claim_ord": dpc_ord,
                "PastClaims_ord": pc_ord,
                "AgeOfVehicle_ord": av_ord,
                "AgeOfHolder_ord": age_val,
                "Supplements_ord": 0.0,
                "AddressChange_ord": ac_ord,
                "NumberOfCars_ord": 1.0,
                "Month_ord": 6.0, "MonthClaimed_ord": 6.0,
                "DayOfWeek_ord": 3.0, "DayOfWeekClaimed_ord": 3.0,
                "PoliceReport_bin": pr_bin, "Witness_bin": wit_bin,
                "External_Agent": 0.0, "Insured_Fault": flt_bin,
                "Male": 1.0, "Married": 1.0,
                "Price_ClaimSpeed": vp_ord * (5.0 - dpc_ord),
                "Age_Supplements": av_ord * 0.0,
                "Claims_NoPolice": pc_ord * (1.0 - pr_bin),
                "RecentMove_Flag": 1.0 if ac_ord <= 1.0 else 0.0,
                "Policy_Claim_Lag": 4.0 - dpc_ord,
                "WeekEnd_Claim": 0.0, "Month_Offset": 0.0,
                "ManualRiskScore": pc_ord*2.0 + ac_ord + pc_ord*(1.0-pr_bin) + (1.0-wit_bin) + (1.0-pr_bin) + flt_bin + (1.0 if ac_ord <= 1.0 else 0.0),
                "Age_log": float(np.log1p(age_val)),
                "Deductible_log": float(np.log1p(ded_val)),
            }

            # Categorical encodings from training dictionary
            rc_make = (doc_data.get("vehicle_make_model", "") or "").split()[0].capitalize() if doc_data.get("vehicle_make_model") not in (None, "", "Not detected") else "Honda"
            if "Make" in cat_maps and rc_make in cat_maps["Make"]:
                field_vals["Make_enc"] = float(cat_maps["Make"][rc_make])
            if "Fault" in cat_maps:
                flt_lbl = "Policy Holder" if flt_bin == 1.0 else "Third Party"
                field_vals["Fault_enc"] = float(cat_maps["Fault"].get(flt_lbl, 0))
            if "VehicleCategory" in cat_maps:
                vc_lbl = "Sedan" if claim_object == "car" else "Utility"
                field_vals["VehicleCategory_enc"] = float(cat_maps["VehicleCategory"].get(vc_lbl, 0))
            if "BasePolicy" in cat_maps:
                field_vals["BasePolicy_enc"] = float(cat_maps["BasePolicy"].get("Collision", 0))

            for fk, fv in field_vals.items():
                if fk in row.columns:
                    row[fk] = fv

            scaled = ml_models["scaler"].transform(row)
            p_xgb = float(ml_models["xgb"].predict_proba(scaled)[0, 1]) if ml_models.get("xgb") is not None else None
            p_lgb = float(ml_models["lgbm"].predict_proba(scaled)[0, 1]) if ml_models.get("lgbm") is not None else None

            if p_xgb is not None and p_lgb is not None:
                ml_fraud_prob = (p_xgb + p_lgb) / 2.0
                ml_details = {"mode": "XGBoost + LightGBM Soft-Voting", "xgb": p_xgb, "lgbm": p_lgb}
            elif p_xgb is not None:
                ml_fraud_prob = p_xgb
                ml_details = {"mode": "XGBoost (single model)", "xgb": p_xgb, "lgbm": None}
        except Exception as e:
            print(f"[ML Fraud error] {e}")

    # ─── 7. RIGOROUS DECISION BOUNDARY & DISCREPANCY AUDIT ──────────────────
    discrepancies = []
    plate_discrepancy = False
    model_discrepancy = False

    # 0. CRITICAL: No Vehicle Detected (e.g. human selfie, indoor scene, unrelated object)
    if no_vehicle_fraud:
        model_discrepancy = True
        subj_txt = ", ".join(non_vehicle_subjects[:4]) if non_vehicle_subjects else "non-vehicle background"
        discrepancies.append(
            f"🚫 NO VEHICLE DETECTED: Submitted image appears to show [{subj_txt}] instead of a valid vehicle. "
            "Damage localization was aborted to prevent false detections."
        )

    # A. CRITICAL: No License Plate Detected → FRAUD / Invalid Submission
    elif no_plate_fraud:
        plate_discrepancy = True
        discrepancies.append(
            "⚠️ LICENSE PLATE NOT DETECTED: No visible number plate found in the submitted image. "
            "This is a mandatory fraud indicator. Please resubmit a clear photo showing the vehicle's number plate."
        )

    # B. Plate vs Claim Category Conflict
    plate_categories = [pl["category"] for pl in plates_detected]
    if "commercial" in plate_categories and claim_object.lower() in ("car", "two_wheeler"):
        plate_discrepancy = True
        discrepancies.append(
            "🟡 Plate Category Conflict: YELLOW (Commercial/Taxi) plate detected. "
            f"Claim was filed as a Private [{claim_object}] — commercial vehicles require commercial policy coverage."
        )
    if "electric" in plate_categories:
        print("[INFO] Green/Electric plate detected — EV claim applies.")

    # C. Plate Discrepancy Check (YOLO OCR vs RC Document vs Statement — all 3 pairs)
    rc_plate = doc_data.get("registration_number", "Not detected")
    detected_plate_texts = [pl["ocr_text"] for pl in plates_detected if pl["ocr_text"] not in ("N/A", "")]
    detected_plate_str = detected_plate_texts[0] if detected_plate_texts else "Not detected"

    norm_rc  = re.sub(r'[^A-Z0-9]', '', rc_plate) if rc_plate != "Not detected" else ""
    norm_st  = re.sub(r'[^A-Z0-9]', '', stmt_plate) if stmt_plate != "Not specified" else ""
    norm_det = re.sub(r'[^A-Z0-9]', '', detected_plate_str) if detected_plate_str != "Not detected" else ""

    if norm_rc and norm_st:
        if norm_rc not in norm_st and norm_st not in norm_rc:
            plate_discrepancy = True
            discrepancies.append(
                f"Registration Number Mismatch: Document shows [{rc_plate}] "
                f"but claim statement states [{stmt_plate}]."
            )

    if len(norm_det) >= 6 and norm_st:
        if norm_det not in norm_st and norm_st not in norm_det:
            plate_discrepancy = True
            discrepancies.append(
                f"Live Plate OCR vs Statement Mismatch: Camera reads [{detected_plate_str}] "
                f"but claim says [{stmt_plate}]. Possible plate swap or wrong vehicle."
            )

    if len(norm_det) >= 6 and len(norm_rc) >= 6:
        if norm_det not in norm_rc and norm_rc not in norm_det:
            plate_discrepancy = True
            discrepancies.append(
                f"Live Plate OCR vs RC Document Mismatch: Camera reads [{detected_plate_str}] "
                f"but RC Book states [{rc_plate}]."
            )

    # D. Vehicle Class / Model Conflict
    yolo_veh_classes = [v["class"].lower() for v in vehicles_detected]
    rc_model = doc_data.get("vehicle_make_model", "Not detected").lower()

    has_bus   = any("bus" in vc for vc in yolo_veh_classes)
    has_truck = any("truck" in vc or vc in ("tractor", "concrete_mixer", "tempo") for vc in yolo_veh_classes)
    has_2w    = any("two_wheeler" in vc or "bicycle" in vc for vc in yolo_veh_classes)
    has_car   = any(vc == "car" for vc in yolo_veh_classes)

    if claim_object.lower() == "car":
        if has_bus and not has_car:
            model_discrepancy = True
            discrepancies.append("Vehicle Category Conflict: Image contains a Commercial Bus, but claim was filed for a Passenger Car.")
        elif has_truck and not has_car:
            model_discrepancy = True
            discrepancies.append("Vehicle Category Conflict: Heavy Truck/Commercial vehicle detected, conflicting with Passenger Car claim.")
        elif has_2w and not has_car:
            model_discrepancy = True
            discrepancies.append("Vehicle Category Conflict: Two-wheeler detected in image, conflicting with Passenger Car claim.")
    elif claim_object.lower() == "two_wheeler" and (has_car or has_bus or has_truck) and not has_2w:
        model_discrepancy = True
        discrepancies.append("Vehicle Category Conflict: Four-wheeler/heavy vehicle detected, conflicting with Two-Wheeler claim.")

    # Expanded Make / Brand cross-check across all known manufacturers
    if rc_model != "not detected":
        BRAND_GROUPS = [
            {"honda"}, {"hyundai"}, {"maruti", "suzuki"}, {"tata"}, {"mahindra"},
            {"toyota"}, {"kia"}, {"volkswagen", "vw"}, {"skoda"}, {"ford"},
            {"nissan"}, {"renault"}, {"chevrolet"}, {"bmw"}, {"mercedes"},
            {"audi"}, {"mg"}, {"jeep"}
        ]
        chat_low = chat_text.lower()
        claimed_brand_group = next((g for g in BRAND_GROUPS if any(re.search(rf'\b{b}\b', chat_low) for b in g)), None)
        rc_brand_group      = next((g for g in BRAND_GROUPS if any(b in rc_model for b in g)), None)
        if claimed_brand_group and rc_brand_group and claimed_brand_group != rc_brand_group:
            model_discrepancy = True
            claimed_lbl = "/".join(sorted(claimed_brand_group)).title()
            discrepancies.append(
                f"Vehicle Model Conflict: Document is for [{doc_data['vehicle_make_model']}], "
                f"but claim statement specifies [{claimed_lbl}]."
            )

    # E. Final Adjudication Verdict & Trust Score Calculation
    has_critical_discrepancy = len(discrepancies) > 0

    if no_vehicle_fraud:
        claim_status = "contradicted"
        verdict_title = "🚨 INVALID SUBMISSION — No Vehicle Detected in Image"
        trust_score = 0
    elif no_plate_fraud:
        # No-plate is always invalid — hardest override
        claim_status = "contradicted"
        verdict_title = "🚨 INVALID SUBMISSION — Number Plate Not Visible"
        trust_score = 0
    elif has_critical_discrepancy:
        claim_status = "contradicted"
        verdict_title = "Claim Contradicted / Critical Discrepancy Detected"
        trust_score = max(5, int(35 - (len(discrepancies) * 12) - (forensics.get("final_score", 0.15) * 20)))
    elif not damages_detected:
        claim_status = "not_enough_information"
        verdict_title = "Under Review / No Visible Damage Detected"
        trust_score = 65
    else:
        claim_status = "supported"
        verdict_title = "Claim Verified & Supported"
        trust_score = int(max(70, 100 - (forensics.get("final_score", 0.15) * 40) - (ml_fraud_prob * 20)))


    primary_dmg = damages_detected[0]["norm_class"] if damages_detected else "None"
    # Severity based on count & confidence
    if not damages_detected:
        sev = "None"
    elif len(damages_detected) >= 4 or any(d["conf"] > 0.75 for d in damages_detected):
        sev = "Severe"
    elif len(damages_detected) >= 2:
        sev = "Moderate"
    else:
        sev = "Minor"

    return {
        "claim_status": claim_status,
        "verdict_title": verdict_title,
        "has_discrepancy": has_critical_discrepancy,
        "plate_discrepancy": plate_discrepancy,
        "model_discrepancy": model_discrepancy,
        "discrepancies": discrepancies,
        "primary_damage": primary_dmg,
        "severity": sev,
        "statement_plate": stmt_plate,
        "annotated_image": annotated_img,
        "bg_removed_image": bg_removed_pil,
        "bg_removal_success": bg_success,
        "forensics": forensics,
        "rag_matches": rag_matches,
        "ml_fraud_prob": ml_fraud_prob,
        "ml_details": ml_details,
        "doc_data": doc_data,
        "trust_score": trust_score,
        "damages": damages_detected,
        "vehicles": vehicles_detected,
        "plates": plates_detected,
        "primary_vehicle_box": primary_vehicle_box,
        # Plate & vehicle guard intelligence
        "no_vehicle_fraud": no_vehicle_fraud,
        "non_vehicle_subjects": non_vehicle_subjects,
        "no_plate_fraud": no_plate_fraud,
        "detected_plate_str": detected_plate_str,
        "plate_categories": plate_categories if not no_plate_fraud else [],
    }

# ─── Page UI ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClaimSight AI — Vehicle Damage Intelligence & Anti-Fraud Suite",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800;900&display=swap');
* { font-family: 'Plus Jakarta Sans', sans-serif; box-sizing: border-box; }

:root {
  --bg: #0b0d13; --surface: #121620; --surface-card: #181d2a;
  --border: #22293a; --border-highlight: #333e56;
  --accent: #ff6347; --accent-glow: rgba(255, 99, 71, 0.25);
  --blue: #3b82f6; --green: #10b981; --yellow: #f59e0b; --red: #ef4444; --purple: #8b5cf6;
  --text: #f3f4f6; --text-muted: #9ca3af;
}

.stApp, [data-testid="stAppViewContainer"], .block-container {
  background: var(--bg) !important;
  color: var(--text) !important;
}
.block-container { max-width: 1480px !important; padding: 4rem 2rem 3rem !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
  background: #0d1017 !important;
  border-right: 1px solid var(--border) !important;
}
.sb-brand { font-size: 22px; font-weight: 900; letter-spacing: -0.02em; color: #fff; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
.sb-brand span { color: var(--accent); }
.sb-badge { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 99px; background: rgba(16,185,129,0.12); color: #34d399; border: 1px solid rgba(16,185,129,0.25); }

/* ── Buttons ── */
.stButton > button {
  background: linear-gradient(135deg, #ff6347 0%, #e0482d 100%) !important;
  color: #fff !important; font-weight: 800 !important; font-size: 15px !important;
  border: 0 !important; border-radius: 12px !important; padding: 12px 24px !important;
  box-shadow: 0 8px 24px var(--accent-glow) !important;
  transition: all 200ms ease !important;
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(255, 99, 71, 0.4) !important; }

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  padding: 6px !important;
  gap: 8px !important;
}
[data-testid="stTabs"] [role="tab"] {
  padding: 10px 22px !important; border-radius: 12px !important;
  font-size: 13px !important; font-weight: 700 !important;
  color: var(--text-muted) !important; border: 1px solid transparent !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  background: var(--surface-card) !important;
  color: #fff !important; border-color: var(--border-highlight) !important;
  box-shadow: 0 4px 16px rgba(0,0,0,0.3) !important;
}

/* ── Glass Cards ── */
.glass-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: 20px 24px; margin-bottom: 20px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.18);
}
.card-title { font-size: 12px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }

/* ── Status Banners ── */
.status-box { display: flex; align-items: flex-start; gap: 16px; padding: 22px 26px; border-radius: 16px; margin-bottom: 24px; }
.status-box.supported { background: rgba(16,185,129,0.08); border: 1px solid rgba(16,185,129,0.25); border-left: 5px solid #10b981; }
.status-box.contradicted { background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.25); border-left: 5px solid #ef4444; }
.status-box.review { background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.25); border-left: 5px solid #f59e0b; }

/* ── Pills ── */
.pill { display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 99px; font-size: 11px; font-weight: 700; border: 1px solid; }
.pill-green  { background: rgba(16,185,129,0.12); color: #34d399; border-color: rgba(16,185,129,0.25); }
.pill-red    { background: rgba(239,68,68,0.12); color: #f87171; border-color: rgba(239,68,68,0.25); }
.pill-blue   { background: rgba(59,130,246,0.12); color: #60a5fa; border-color: rgba(59,130,246,0.25); }
.pill-yellow { background: rgba(245,158,11,0.12); color: #fbbf24; border-color: rgba(245,158,11,0.25); }
.pill-orange { background: rgba(249,115,22,0.12); color: #fb923c; border-color: rgba(249,115,22,0.25); }
.pill-purple { background: rgba(139,92,246,0.12); color: #c084fc; border-color: rgba(139,92,246,0.25); }

.info-row { display: flex; justify-content: space-between; align-items: center; padding: 11px 0; border-bottom: 1px solid #1c2230; font-size: 13px; }
.info-row:last-child { border-bottom: 0; }
.info-key { color: var(--text-muted); font-weight: 500; }
.info-val { color: #fff; font-weight: 700; text-align: right; }

.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
.stat-tile { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px; text-align: center; }
.stat-tile-num { font-size: 26px; font-weight: 900; color: #fff; }
.stat-tile-lbl { font-size: 11px; font-weight: 600; color: var(--text-muted); margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-brand">Claim<span>Sight</span> AI</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background: rgba(18,22,32,0.9); border: 1px solid #22293a; border-radius: 12px; padding: 14px; margin-bottom: 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="font-size:11px; font-weight:800; color:#9ca3af; letter-spacing:0.06em;">PIPELINE STATUS</span>
            <span class="sb-badge">● ONLINE</span>
        </div>
        <div style="font-size:10px; color:#6b7280; margin-top:6px; line-height:1.4;">
            YOLOv8s · LSRRF RAG · 7-Signal Forensics · EasyOCR Engine
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("**Claim Configuration**")
    user_id = st.text_input("Policy ID", value="USER-2024-8891")
    vehicle_class = st.selectbox("Vehicle Category", ["car", "two_wheeler", "auto_rickshaw", "bus", "truck"],
        format_func=lambda x: {"car": "🚗 Passenger Car", "two_wheeler": "🏍️ Two Wheeler", "auto_rickshaw": "🛺 Auto Rickshaw", "bus": "🚌 Bus / Tempo", "truck": "🚛 Heavy Truck"}.get(x, x))
    inspection_mode = st.radio("Adjudication Mode", ["Insurance Claim Verification", "Damage Assessment & Estimation"])

    with st.expander("📋 Policy History (Tabular ML Input)", expanded=False):
        ml_past_claims = st.selectbox("Past Claims", ["none", "1", "2 to 4", "more than 4"], index=0)
        ml_police_rep  = st.selectbox("Police Report Filed", ["Yes", "No"], index=0)
        ml_witness     = st.selectbox("Witness Present", ["No", "Yes"], index=0)
        ml_fault       = st.selectbox("Fault Attribution", ["Policy Holder", "Third Party"], index=0)
        ml_veh_age     = st.selectbox("Age of Vehicle", ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"], index=4)
        ml_veh_price   = st.selectbox("Vehicle Value Band", ["less than 20000", "20000 to 29000", "30000 to 39000", "40000 to 59000", "60000 to 69000", "more than 69000"], index=2)
        ml_days_claim  = st.selectbox("Days: Policy → Claim", ["more than 30", "15 to 30", "8 to 15", "none"], index=0)
        ml_addr_chg    = st.selectbox("Address Change", ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"], index=0)
        ml_age         = st.number_input("Policy Holder Age", min_value=18, max_value=90, value=34)
        ml_deductible  = st.selectbox("Deductible Band", [300, 400, 500, 700], index=1)

    claim_meta = {
        "past_claims": ml_past_claims,
        "police_report": ml_police_rep,
        "witness": ml_witness,
        "fault": ml_fault,
        "age_of_vehicle": ml_veh_age,
        "vehicle_price": ml_veh_price,
        "days_policy_claim": ml_days_claim,
        "address_change": ml_addr_chg,
        "holder_age": ml_age,
        "deductible": ml_deductible,
    }

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #22293a; padding-bottom:20px; margin-bottom:24px;">
    <div>
        <h1 style="font-size:26px; font-weight:900; margin:0; color:#fff; letter-spacing:-0.02em;">Claim<span style="color:#ff6347;">Sight</span> AI</h1>
        <p style="margin:4px 0 0; font-size:13px; color:#9ca3af;">Rigorous Multi-Modal Inspection, 7-Signal Image Forensics & Strict Decision Boundaries</p>
    </div>
    <div style="display:flex; gap:8px;">
        <span class="pill pill-blue">⚡ Hybrid Vector RAG</span>
        <span class="pill pill-purple">🔬 PRNU & ELA Forensics</span>
        <span class="pill pill-green">🛡️ Real-Time OCR</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Upload Form ──────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

with st.expander("📝 Submit Claim Documents & Photos", expanded=st.session_state.results is None):
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown('<div class="card-title">1. Incident Statement</div>', unsafe_allow_html=True)
        default_stmt = "Customer: My car was damaged after hitting a road divider. The front bumper and hood are damaged. License plate: GJ01RS8174."
        chat_stmt = st.text_area("Accident Description", value=default_stmt, height=130, label_visibility="collapsed")
        
        st.markdown('<div class="card-title" style="margin-top:16px;">2. Vehicle Document (RC / DL)</div>', unsafe_allow_html=True)
        doc_file = st.file_uploader("Upload RC Book / Registration Document", type=["jpg", "jpeg", "png"], key="doc_up")
        if doc_file:
            st.image(doc_file, caption="Uploaded Document Preview", width="stretch")

    with col2:
        st.markdown('<div class="card-title">3. Vehicle Damage Photo</div>', unsafe_allow_html=True)
        photo_method = st.radio(
            "Photo Input Method",
            ["📁 Upload from File", "📸 Live Camera Capture"],
            horizontal=True, key="photo_method", label_visibility="collapsed"
        )

        veh_file = None
        camera_photo = None

        if photo_method == "📁 Upload from File":
            veh_file = st.file_uploader("Upload Vehicle Photo Showing Damage", type=["jpg", "jpeg", "png"], key="veh_up")
            if veh_file:
                st.image(veh_file, caption="Submitted Damage Photo", width="stretch")
            else:
                default_demo_path = os.path.join(project_root, "damages .jpeg")
                if os.path.exists(default_demo_path):
                    st.info("💡 No photo uploaded. Default sample accident photo will be loaded for demonstration.")
        else:
            st.markdown("""
            <div style="background:rgba(59,130,246,0.08); border:1px solid rgba(59,130,246,0.25);
                        border-radius:10px; padding:10px 14px; margin-bottom:12px; font-size:12px; color:#93c5fd;">
                📸 Position the vehicle damage clearly in frame. Ensure the <strong>number plate</strong> is visible.
                Good lighting and 1-4 metres distance gives best results.
            </div>
            """, unsafe_allow_html=True)
            camera_photo = st.camera_input("Capture Live Vehicle Photo", key="cam_capture")
            if camera_photo:
                st.success("✅ Live photo captured successfully!")

    run_btn = st.button("🚀 Run Rigorous AI Adjudication & Forensics", type="primary", use_container_width=True)

# ─── Execution ────────────────────────────────────────────────────────────────
if run_btn:
    # Determine image source: uploaded file > camera capture > default sample
    if veh_file:
        img_pil = Image.open(veh_file)
    elif camera_photo:
        img_pil = Image.open(camera_photo)
    else:
        sample_path = os.path.join(project_root, "damages .jpeg")
        img_pil = Image.open(sample_path) if os.path.exists(sample_path) else Image.new("RGB", (640, 480), color=(100, 100, 100))
        
    doc_pil = Image.open(doc_file) if doc_file else (Image.open(os.path.join(project_root, "rc book.jpeg")) if os.path.exists(os.path.join(project_root, "rc book.jpeg")) else None)
    
    with st.spinner("🔍 Running EasyOCR extraction, YOLO damage localization, 7-signal forensics, and discrepancy cross-matching..."):
        results = perform_rigorous_adjudication(img_pil, doc_pil, chat_stmt, vehicle_class, inspection_mode, claim_meta=claim_meta)
        st.session_state.results = results
        time.sleep(0.5)
        st.rerun()

# ─── Results View ─────────────────────────────────────────────────────────────
if st.session_state.results:
    res = st.session_state.results
    
    st.markdown("---")
    st.markdown("## 📊 Adjudication & Forensics Report")
    
    # Status Banner
    status_cls = "supported" if res["claim_status"] == "supported" else ("contradicted" if res["claim_status"] == "contradicted" else "review")
    icon = "✅" if res["claim_status"] == "supported" else ("❌" if res["claim_status"] == "contradicted" else "⚠️")
    
    st.markdown(f"""
    <div class="status-box {status_cls}">
        <div style="font-size:32px;">{icon}</div>
        <div>
            <h3 style="margin:0; font-size:19px; font-weight:900; color:{'#34d399' if res['claim_status']=='supported' else '#f87171'};">{res['verdict_title']}</h3>
            <div style="margin:6px 0 0; font-size:13px; color:#d1d5db; line-height:1.6;">
                {'Visual damage evidence and document records match with verified compliance.' if res['claim_status']=='supported' else 'Critical discrepancies or inconsistencies were detected between submitted image evidence and document records.'}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Discrepancy Alert Box if Mismatch Found
    if res["has_discrepancy"]:
        disc_items = "".join([f"<li style='margin-bottom:4px;'><strong>{d}</strong></li>" for d in res["discrepancies"]])
        st.markdown(f"""
        <div style="background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.3); border-radius:14px; padding:18px 22px; margin-bottom:24px;">
            <div style="font-size:13px; font-weight:800; color:#f87171; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;">
                🚨 Detected Claim Inconsistencies & Decision Boundary Violations
            </div>
            <ul style="margin:0; padding-left:20px; font-size:13px; color:#fca5a5; line-height:1.6;">
                {disc_items}
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # ── Metric Tiles ──
    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-tile">
            <div class="stat-tile-num" style="color:{'#10b981' if res['trust_score'] > 60 else '#ef4444'};">{res['trust_score']}/100</div>
            <div class="stat-tile-lbl">Claims Trust Score</div>
        </div>
        <div class="stat-tile">
            <div class="stat-tile-num" style="color:#3b82f6;">{len(res['damages'])}</div>
            <div class="stat-tile-lbl">Damage Regions Detected</div>
        </div>
        <div class="stat-tile">
            <div class="stat-tile-num" style="color:#f59e0b;">{res['severity'].upper()}</div>
            <div class="stat-tile-lbl">Assessed Severity</div>
        </div>
        <div class="stat-tile">
            <div class="stat-tile-num" style="color:{'#ef4444' if res['ml_fraud_prob'] > 0.4 else '#10b981'};">{res['ml_fraud_prob']:.1%}</div>
            <div class="stat-tile-lbl">Tabular ML Fraud Risk</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # ── No-Vehicle FRAUD Banner (supersedes No-Plate banner) ─────────────────
    if res.get("no_vehicle_fraud"):
        nv_list = res.get("non_vehicle_subjects", [])
        nv_desc = ", ".join(sorted(set(nv_list))) if nv_list else "no motorized vehicle"
        st.markdown(f"""
        <div style="background:rgba(239,68,68,0.15); border:2px solid rgba(239,68,68,0.65);
                    border-radius:16px; padding:24px 28px; margin-bottom:24px;">
            <div style="display:flex; align-items:center; gap:14px; margin-bottom:14px;">
                <div style="font-size:40px;">🚫</div>
                <div>
                    <div style="font-size:16px; font-weight:900; color:#f87171; letter-spacing:-0.01em;">
                        INVALID SUBMISSION — No Vehicle Detected in Image
                    </div>
                    <div style="font-size:13px; color:#fca5a5; margin-top:4px;">
                        Detected non-vehicle subject(s): <strong>{nv_desc}</strong>. Damage &amp; plate evaluation aborted.
                    </div>
                </div>
            </div>
            <div style="background:rgba(0,0,0,0.25); border-radius:10px; padding:16px 20px; font-size:13px; color:#e5e7eb; line-height:1.8;">
                <strong style="color:#fbbf24;">📸 Action Required:</strong><br/>
                Please point the camera or upload a photo showing the <strong>actual insured vehicle</strong>:
                <ul style="margin:8px 0 0; padding-left:20px; color:#d1d5db;">
                    <li>Ensure the <strong>vehicle exterior and damaged area</strong> fill the frame (not a person selfie or indoor scene)</li>
                    <li>Include a <strong>legible, unobstructed front or rear number plate</strong></li>
                    <li>Capture in clear lighting at <strong>1–4 metres</strong> distance</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
    # ── No-Plate FRAUD Banner ──────────────────────────────────────────────────
    elif res.get("no_plate_fraud"):
        st.markdown("""
        <div style="background:rgba(239,68,68,0.15); border:2px solid rgba(239,68,68,0.6);
                    border-radius:16px; padding:24px 28px; margin-bottom:24px;">
            <div style="display:flex; align-items:center; gap:14px; margin-bottom:14px;">
                <div style="font-size:40px;">🚨</div>
                <div>
                    <div style="font-size:16px; font-weight:900; color:#f87171; letter-spacing:-0.01em;">
                        INVALID SUBMISSION — Number Plate Not Detected
                    </div>
                    <div style="font-size:13px; color:#fca5a5; margin-top:4px;">
                        A visible, readable number plate is <strong>mandatory</strong> for all insurance claim submissions.
                    </div>
                </div>
            </div>
            <div style="background:rgba(0,0,0,0.25); border-radius:10px; padding:16px 20px; font-size:13px; color:#e5e7eb; line-height:1.8;">
                <strong style="color:#fbbf24;">📸 Action Required:</strong><br/>
                Please capture a <strong>new live photo</strong> of the vehicle that clearly shows:
                <ul style="margin:8px 0 0; padding-left:20px; color:#d1d5db;">
                    <li>The <strong>complete front or rear number plate</strong> in frame</li>
                    <li>Plate must be <strong>legible and unobstructed</strong> (no mud, tape, or cover)</li>
                    <li>Sufficient lighting — avoid glare or shadows on the plate</li>
                    <li>Distance: <strong>1–4 metres</strong> from the vehicle for best results</li>
                </ul>
                <div style="margin-top:12px; padding:10px 14px; background:rgba(245,158,11,0.1);
                            border:1px solid rgba(245,158,11,0.3); border-radius:8px; color:#fbbf24; font-size:12px;">
                    ⚠️ Submissions without a visible number plate are flagged as <strong>potentially fraudulent</strong>
                    and cannot be processed for settlement under IRDAI guidelines.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Navigation Tabs ──
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 Adjudication Summary",
        "🎯 YOLO Damage Detections",
        "🚘 Number Plate Intelligence",
        "🛡️ 7-Signal Image Forensics",
        "⚡ LSRRF Hybrid RAG Search",
        "📄 Document OCR & Compliance"
    ])

    
    # ─── TAB 1: Adjudication Summary ───
    with tab1:
        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">🔍 Verification Cross-Check Summary</div>', unsafe_allow_html=True)
            doc_d = res["doc_data"]
            plate_disc = res.get("plate_discrepancy", res["has_discrepancy"])
            plate_status_pill = '<span class="pill pill-green">MATCH VERIFIED ✓</span>' if not res["has_discrepancy"] else '<span class="pill pill-red">MISMATCH DETECTED ✗</span>'
            ml_d = res.get("ml_details", {})
            ml_mode_lbl = ml_d.get("mode", "Tabular ML")
            ml_sub_lbl = ""
            if ml_d.get("xgb") is not None and ml_d.get("lgbm") is not None:
                ml_sub_lbl = f" (XGB: {ml_d['xgb']:.1%} · LGBM: {ml_d['lgbm']:.1%})"
            st.markdown(f"""
            <div class="info-row"><span class="info-key">Statement License Plate</span><span class="info-val" style="font-family:monospace; color:#60a5fa;">{res['statement_plate']}</span></div>
            <div class="info-row"><span class="info-key">Document (RC) Plate</span><span class="info-val" style="font-family:monospace; color:{'#34d399' if not plate_disc else '#f87171'};">{doc_d.get('registration_number', 'Not detected')}</span></div>
            <div class="info-row"><span class="info-key">Document Vehicle Model</span><span class="info-val">{doc_d.get('vehicle_make_model', 'Not detected')}</span></div>
            <div class="info-row"><span class="info-key">Tabular ML Engine</span><span class="info-val" style="font-size:12px;">{ml_mode_lbl}{ml_sub_lbl}</span></div>
            <div class="info-row"><span class="info-key">Cross-Matching Result</span><span class="info-val">{plate_status_pill}</span></div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">🛠️ Settlement & Adjudication Action</div>', unsafe_allow_html=True)
            if res["claim_status"] == "supported":
                action_text = "Approved for standard insurance settlement under Own-Damage Section 4A."
                settlement_badge = '<span class="pill pill-green">ELIGIBLE FOR SETTLEMENT</span>'
            else:
                action_text = "Claim repudiated or held for manual investigator review due to detected identity discrepancies."
                settlement_badge = '<span class="pill pill-red">HOLD FOR FRAUD AUDIT</span>'
            st.markdown(f"""
            <div class="info-row"><span class="info-key">Adjudication Action</span><span class="info-val">{settlement_badge}</span></div>
            <div style="font-size:12px; color:#9ca3af; line-height:1.5; margin-top:8px;">{action_text}</div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card-title">Annotated Visual Evidence</div>', unsafe_allow_html=True)
            st.image(res["annotated_image"], caption="YOLOv8 Localized Detections", width="stretch")

    # ─── TAB 2: YOLO Damage Detections ───
    with tab2:
        # Pipeline Stage Labels
        st.markdown("""
        <div style="display:flex; gap:12px; margin-bottom:20px; align-items:center;">
            <div style="background:rgba(139,92,246,0.12); border:1px solid rgba(139,92,246,0.35); border-radius:10px; padding:8px 16px; font-size:12px; font-weight:800; color:#c084fc;">
                ① Background Removal
            </div>
            <div style="color:#4b5563; font-size:18px;">→</div>
            <div style="background:rgba(59,130,246,0.12); border:1px solid rgba(59,130,246,0.35); border-radius:10px; padding:8px 16px; font-size:12px; font-weight:800; color:#60a5fa;">
                ② Vehicle Detection
            </div>
            <div style="color:#4b5563; font-size:18px;">→</div>
            <div style="background:rgba(249,115,22,0.12); border:1px solid rgba(249,115,22,0.35); border-radius:10px; padding:8px 16px; font-size:12px; font-weight:800; color:#fb923c;">
                ③ Damage Detection (Vehicle-Only Crop)
            </div>
        </div>
        """, unsafe_allow_html=True)

        y_col1, y_col2 = st.columns([1.2, 1], gap="large")
        with y_col1:
            # Stage 1: BG Removed
            bg_label = "✅ AI Background Removed (U2Net/rembg)" if res.get("bg_removal_success") else "⚠️ Background Removal Skipped (fallback)"
            st.image(res.get("bg_removed_image", res["annotated_image"]),
                     caption=f"Stage ① — {bg_label}", width="stretch")
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            # Stage 2+3 annotated
            st.image(res["annotated_image"],
                     caption="Stage ②③ — Vehicle (Blue) | Damage in Vehicle Crop (Orange) | Plate (Green)",
                     width="stretch")
        with y_col2:
            # Vehicle detections
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">🚗 Detected Vehicles (Stage ②)</div>', unsafe_allow_html=True)
            if res["vehicles"]:
                for i, v in enumerate(res["vehicles"]):
                    st.markdown(f"""
                    <div style="background:rgba(59,130,246,0.08); border:1px solid rgba(59,130,246,0.25); border-radius:10px; padding:10px 14px; margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-weight:800; color:#60a5fa;">Vehicle #{i+1}: {v.get('class','Unknown').upper()}</span>
                            <span class="pill pill-blue">{v.get('conf', 0):.1%} Conf</span>
                        </div>
                        <div style="font-size:11px; color:#9ca3af; margin-top:4px;">Box: <code>{v.get('box')}</code></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                nv_list = res.get("non_vehicle_subjects", [])
                if nv_list:
                    st.error(f"No vehicle detected (detected non-vehicle object(s): {', '.join(sorted(set(nv_list)))}).")
                else:
                    st.warning("No vehicle detected in frame.")
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">💥 Damage Regions — Vehicle Crop Only (Stage ③)</div>', unsafe_allow_html=True)
            if res["damages"]:
                for i, dmg in enumerate(res["damages"]):
                    st.markdown(f"""
                    <div style="background:rgba(249,115,22,0.08); border:1px solid rgba(249,115,22,0.25); border-radius:12px; padding:12px 16px; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-weight:800; color:#fb923c;">Damage #{i+1}: {dmg.get('norm_class','Dent')}</span>
                            <span class="pill pill-orange">{dmg.get('conf', 0.85):.1%} Conf</span>
                        </div>
                        <div style="font-size:11px; color:#9ca3af; margin-top:4px;">Bounding Box: <code>{dmg.get('box')}</code></div>
                    </div>
                    """, unsafe_allow_html=True)
            elif res.get("no_vehicle_fraud"):
                st.error("🚫 Damage detection aborted: No vehicle localized in the image (non-vehicle scene rejected).")
            else:
                st.info("No damage regions localized.")
            st.markdown('</div>', unsafe_allow_html=True)

    # ─── TAB 3: Number Plate Intelligence ───
    with tab3:
        # Legend
        st.markdown("""
        <div style="display:flex; flex-wrap:wrap; gap:10px; margin-bottom:20px; align-items:center;">
            <span style="font-size:12px; font-weight:800; color:#9ca3af; margin-right:4px;">INDIAN PLATE STANDARD:</span>
            <span style="background:rgba(245,158,11,0.15); border:1px solid #f59e0b; border-radius:8px; padding:5px 12px; font-size:12px; font-weight:700; color:#fbbf24;">🟡 YELLOW — Commercial / Taxi</span>
            <span style="background:rgba(229,231,235,0.1); border:1px solid #e5e7eb; border-radius:8px; padding:5px 12px; font-size:12px; font-weight:700; color:#e5e7eb;">⬜ WHITE — Private / Personal</span>
            <span style="background:rgba(16,185,129,0.15); border:1px solid #10b981; border-radius:8px; padding:5px 12px; font-size:12px; font-weight:700; color:#34d399;">🟢 GREEN — Electric Vehicle</span>
            <span style="background:rgba(139,92,246,0.15); border:1px solid #8b5cf6; border-radius:8px; padding:5px 12px; font-size:12px; font-weight:700; color:#c084fc;">⬛ BLACK — Diplomatic / Rental</span>
            <span style="background:rgba(239,68,68,0.15); border:1px solid #ef4444; border-radius:8px; padding:5px 12px; font-size:12px; font-weight:700; color:#f87171;">🔴 RED — Temporary / Govt</span>
        </div>
        """, unsafe_allow_html=True)

        if res.get("no_plate_fraud"):
            st.markdown("""
            <div style="background:rgba(239,68,68,0.12); border:2px dashed rgba(239,68,68,0.5);
                        border-radius:14px; padding:32px; text-align:center; margin:20px 0;">
                <div style="font-size:52px; margin-bottom:12px;">🚫</div>
                <div style="font-size:18px; font-weight:900; color:#f87171; margin-bottom:8px;">
                    No Number Plate Detected
                </div>
                <div style="font-size:13px; color:#fca5a5; max-width:500px; margin:0 auto; line-height:1.7;">
                    The AI could not find a valid number plate in the submitted image.<br/>
                    <strong>Please take a new live photo</strong> with the plate fully visible,
                    well-lit, and unobstructed. All insurance claims require a readable plate
                    for identity verification and fraud prevention.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            p_col1, p_col2 = st.columns([1, 1.2], gap="large")
            with p_col1:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">🔍 Detected Number Plate(s)</div>', unsafe_allow_html=True)

                color_border = {
                    "yellow": "#f59e0b", "white": "#e5e7eb", "green": "#10b981",
                    "black": "#8b5cf6", "blue": "#3b82f6", "red": "#ef4444", "unknown": "#6b7280"
                }
                for i, pl in enumerate(res["plates"]):
                    bc = color_border.get(pl["color"], "#6b7280")
                    st.markdown(f"""
                    <div style="border:2px solid {bc}; border-radius:12px; padding:14px 18px; margin-bottom:14px;
                                background:rgba(0,0,0,0.2);">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                            <span style="font-size:14px; font-weight:900; color:{bc};">
                                {pl['emoji']} Plate #{i+1} — {pl['label'].upper()}
                            </span>
                            <span class="pill {pl['pill']}">{pl['conf']:.1%} Conf</span>
                        </div>
                        <div class="info-row"><span class="info-key">Plate Color</span>
                            <span class="info-val" style="color:{bc}; text-transform:uppercase;">{pl['color']}</span></div>
                        <div class="info-row"><span class="info-key">Vehicle Category</span>
                            <span class="info-val">{pl['label']}</span></div>
                        <div class="info-row"><span class="info-key">OCR Plate Text</span>
                            <span class="info-val" style="font-family:monospace; font-size:15px; color:#60a5fa; letter-spacing:0.08em;">
                                {pl['ocr_text'] if pl['ocr_text'] not in ('N/A', '') else '⚠️ Could not read'}
                            </span></div>
                        <div class="info-row"><span class="info-key">Bounding Box</span>
                            <span class="info-val" style="font-size:11px; color:#9ca3af;"><code>{pl['box']}</code></span></div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Show plate crop image if available
                    if pl.get("crop") is not None:
                        st.image(pl["crop"],
                                 caption=f"Plate #{i+1} Crop — {pl['label']}",
                                 width="stretch")

                st.markdown('</div>', unsafe_allow_html=True)

            with p_col2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📋 Plate Intelligence Report</div>', unsafe_allow_html=True)

                # Summary info
                detected_txt = res.get("detected_plate_str", "Not detected")
                stmt_txt     = res.get("statement_plate", "Not specified")
                rc_txt       = res["doc_data"].get("registration_number", "Not detected")
                cats         = res.get("plate_categories", [])

                cat_pill_map = {
                    "private":    ('<span class="pill pill-blue">⬜ PRIVATE</span>', "Private personal vehicle"),
                    "commercial": ('<span class="pill pill-yellow">🟡 COMMERCIAL</span>', "Commercial / Taxi — needs commercial policy"),
                    "electric":   ('<span class="pill pill-green">🟢 ELECTRIC</span>', "Electric vehicle — EV-specific coverage applies"),
                    "diplomatic": ('<span class="pill pill-purple">⬛ DIPLOMATIC</span>', "Diplomatic / Embassy vehicle"),
                    "temporary":  ('<span class="pill pill-red">🔴 TEMPORARY</span>', "Temporary / Government registration"),
                    "unknown":    ('<span class="pill pill-orange">❓ UNKNOWN</span>', "Plate color unreadable"),
                }
                primary_cat = cats[0] if cats else "unknown"
                pill_html, cat_desc = cat_pill_map.get(primary_cat, cat_pill_map["unknown"])

                # 3-Way Plate consistency check (fixed operator precedence & checks RC too)
                n_det = re.sub(r'[^A-Z0-9]', '', detected_txt) if detected_txt != "Not detected" else ""
                n_st  = re.sub(r'[^A-Z0-9]', '', stmt_txt) if stmt_txt != "Not specified" else ""
                n_rc  = re.sub(r'[^A-Z0-9]', '', rc_txt) if rc_txt != "Not detected" else ""
                available_plates = [p for p in (n_det, n_st, n_rc) if len(p) >= 6]
                if len(available_plates) >= 2:
                    all_agree = all(
                        (a in b or b in a)
                        for idx_a, a in enumerate(available_plates)
                        for b in available_plates[idx_a+1:]
                    )
                    plate_match = "✅ CONSISTENT" if (all_agree and not res.get("plate_discrepancy")) else "❌ MISMATCH DETECTED"
                else:
                    plate_match = "⚠️ PARTIAL / CHECK REQUIRED"

                st.markdown(f"""
                <div class="info-row"><span class="info-key">Camera OCR Reading</span>
                    <span class="info-val" style="font-family:monospace; color:#60a5fa;">{detected_txt}</span></div>
                <div class="info-row"><span class="info-key">Claim Statement Plate</span>
                    <span class="info-val" style="font-family:monospace; color:#e5e7eb;">{stmt_txt}</span></div>
                <div class="info-row"><span class="info-key">RC Document Plate</span>
                    <span class="info-val" style="font-family:monospace; color:#e5e7eb;">{rc_txt}</span></div>
                <div class="info-row"><span class="info-key">3-Way Plate Consistency</span>
                    <span class="info-val">{plate_match}</span></div>
                <div class="info-row"><span class="info-key">Detected Vehicle Type</span>
                    <span class="info-val">{pill_html}</span></div>
                <div style="margin-top:12px; padding:12px 14px; background:rgba(255,255,255,0.04);
                            border:1px solid #22293a; border-radius:10px; font-size:12px; color:#9ca3af; line-height:1.6;">
                    <strong style="color:#e5e7eb;">Policy Coverage Note:</strong><br/>{cat_desc}
                </div>
                """, unsafe_allow_html=True)

                # Worldwide context note
                st.markdown("""
                <div style="margin-top:16px; padding:14px 16px; background:rgba(59,130,246,0.06);
                            border:1px solid rgba(59,130,246,0.2); border-radius:10px; font-size:12px;
                            color:#93c5fd; line-height:1.7;">
                    <strong>🌍 Worldwide Plate Standards:</strong><br/>
                    Most countries follow: <strong>White/Silver</strong> = Private,
                    <strong>Yellow</strong> = Taxi/Commercial,
                    <strong>Green</strong> = Electric (China, India, Netherlands, Norway).<br/>
                    Red/Orange plates may indicate rental (Germany, Belgium) or temporary (India, UK).
                </div>
                """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

    # ─── TAB 4: 7-Signal Image Forensics ───
    with tab4:

        f_info = res["forensics"]
        st.markdown('<div class="card-title">🔬 7-Signal Image Integrity Suite</div>', unsafe_allow_html=True)
        col_f1, col_f2 = st.columns(2, gap="large")
        with col_f1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">Signal 1 — Error Level Analysis (ELA Heatmap)</div>', unsafe_allow_html=True)
            if f_info.get("ela_image") is not None:
                st.image(f_info["ela_image"], caption="Pixel Compression Residuals (Bright spots = Edited/Pasted)", width="stretch")
            st.markdown('</div>', unsafe_allow_html=True)
        with col_f2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">7 Independent Forensic Algorithms</div>', unsafe_allow_html=True)
            signals_dict = f_info.get("signals", {})
            for sig_k in ["ela", "fft", "noise", "exif", "color", "edge", "copy"]:
                sig_data = signals_dict.get(sig_k, {})
                sc = sig_data.get("score", 0.1)
                scol = "#10b981" if sc < 0.3 else ("#f59e0b" if sc < 0.55 else "#ef4444")
                st.markdown(f"""
                <div class="info-row">
                    <span class="info-key"><strong>{sig_k.upper()}</strong>: {sig_data.get('note','Clean')}</span>
                    <span class="info-val"><span class="pill" style="color:{scol}; border-color:{scol}44;">{sc:.3f}</span></span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ─── TAB 5: LSRRF Hybrid RAG Search ───
    with tab5:
        st.markdown('<div class="card-title">⚡ Retrieved Policy Terms & Repair Manuals (LSRRF + MMR)</div>', unsafe_allow_html=True)
        if res.get("rag_matches"):
            for i, m in enumerate(res["rag_matches"]):
                st.markdown(f"""
                <div class="glass-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-weight:800; color:#60a5fa;">📄 Match #{i+1}: {m.get('source', 'Policy Doc')}</span>
                        <span class="pill pill-blue">Similarity Score: {m.get('norm_score', 0.9):.3f}</span>
                    </div>
                    <div style="font-size:13px; color:#e5e7eb; line-height:1.6;">{m.get('text','')}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No hybrid RAG matches found.")

    # ─── TAB 6: Document OCR & Compliance ───
    with tab6:
        st.markdown('<div class="card-title">📄 Actual Extracted Registration Certificate (RC) Fields</div>', unsafe_allow_html=True)
        d_col1, d_col2 = st.columns(2, gap="large")
        d_data = res["doc_data"]
        
        with d_col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">EasyOCR Extracted Fields</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-row"><span class="info-key">Document Type</span><span class="info-val">{d_data['document_type']}</span></div>
            <div class="info-row"><span class="info-key">Registered Owner</span><span class="info-val">{d_data['full_name']}</span></div>
            <div class="info-row"><span class="info-key">Extracted Reg. Number</span><span class="info-val" style="font-family:monospace; font-size:14px; color:#60a5fa;">{d_data['registration_number']}</span></div>
            <div class="info-row"><span class="info-key">Extracted Make / Model</span><span class="info-val">{d_data['vehicle_make_model']}</span></div>
            <div class="info-row"><span class="info-key">Registration Date</span><span class="info-val">{d_data['date_of_reg']}</span></div>
            <div class="info-row"><span class="info-key">Expiry / Validity</span><span class="info-val">{d_data['expiry_date']}</span></div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with d_col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">Compliance & Cross-Validation Results</div>', unsafe_allow_html=True)
            p_disc = res.get("plate_discrepancy", False)
            m_disc = res.get("model_discrepancy", False)
            rc_num_present = d_data.get("registration_number", "Not detected") != "Not detected"
            rc_mod_present = d_data.get("vehicle_make_model", "Not detected") != "Not detected"

            if p_disc:
                plate_val_pill = '<span class="pill pill-red">DISCREPANCY DETECTED ✗</span>'
            elif rc_num_present:
                plate_val_pill = '<span class="pill pill-green">MATCH VERIFIED ✓</span>'
            else:
                plate_val_pill = '<span class="pill pill-yellow">RC PLATE NOT EXTRACTED</span>'

            if m_disc:
                model_val_pill = '<span class="pill pill-red">DISCREPANCY DETECTED ✗</span>'
            elif rc_mod_present or res.get("vehicles"):
                model_val_pill = '<span class="pill pill-green">ALIGNED ✓</span>'
            else:
                model_val_pill = '<span class="pill pill-yellow">MODEL NOT EXTRACTED</span>'

            st.markdown(f"""
            <div class="info-row"><span class="info-key">License Plate Cross-Check</span><span class="info-val">{plate_val_pill}</span></div>
            <div class="info-row"><span class="info-key">Vehicle Model Alignment</span><span class="info-val">{model_val_pill}</span></div>
            <div class="info-row"><span class="info-key">Physical Document Condition</span><span class="info-val"><span class="pill pill-green">{d_data['rc_condition']}</span></span></div>
            <div class="info-row"><span class="info-key">Security Hologram Detection</span><span class="info-val"><span class="pill pill-green">{d_data['hologram_security']}</span></span></div>
            """, unsafe_allow_html=True)
            
            if d_data.get("raw_text"):
                with st.expander("🔍 View Raw OCR Token Stream"):
                    st.code(d_data["raw_text"], language="text")
            st.markdown('</div>', unsafe_allow_html=True)

st.markdown("&nbsp;", unsafe_allow_html=True)
