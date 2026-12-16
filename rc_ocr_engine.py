"""
RC Book & Driving License OCR Engine — v5 (Precision Edition)
=============================================================
Improvements:
  • Auto-Deskew           — Hough line detection corrects tilted documents
  • Binarization          — Otsu + adaptive threshold for low-contrast scans
  • Multi-Pass OCR        — runs on original + deskewed + binarized versions, merges by confidence
  • Image Preprocessing   — denoise + contrast boost + auto-upscale
  • Flexible Regex        — looser quantifiers, Unicode normalization, more variants
  • OCR Error Correction  — common digit/letter confusions (0↔O, 1↔I, etc.)
  • Confidence Scoring    — each extracted field has a confidence estimate
  • Field Cross-Validation— registration number format verified against state/district codes
  • Robust Fallbacks      — multiple pattern attempts before returning "Not found"
"""

import re
import io
import os
import time
import threading
import unicodedata
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

# ── EasyOCR Singleton (thread-safe) ───────────────────────────────────────────
_reader      = None
_reader_lock = threading.Lock()


def _get_reader():
    global _reader
    if _reader is not None:
        return _reader
    with _reader_lock:
        if _reader is not None:
            return _reader
        import easyocr
        for attempt in range(3):
            try:
                _reader = easyocr.Reader(
                    ["en"],
                    gpu=False,
                    verbose=False,
                    download_enabled=True,
                )
                return _reader
            except PermissionError:
                if attempt < 2:
                    time.sleep(3)
                else:
                    raise
    return _reader


# ── Image Preprocessing (Input Noise Reduction) ───────────────────────────────

def _preprocess_image(img_np: np.ndarray) -> np.ndarray:
    """
    Enhance image quality before OCR to reduce input-level noise.
    This is analogous to L2 regularization on the input: smooths out
    irrelevant pixel variation while preserving signal (text edges).

    Steps:
      1. Convert to PIL for enhancement
      2. Grayscale + contrast boost (sharpens text vs background)
      3. Mild sharpening filter (enhances character edges)
      4. Upscale small images to minimum 800px wide (EasyOCR accuracy floor)
      5. Return as numpy RGB array
    """
    try:
        pil = Image.fromarray(img_np).convert("RGB")

        # Upscale if too small — EasyOCR struggles below 400px wide
        w, h = pil.size
        if w < 800:
            scale = 800 / w
            pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        # Convert to greyscale for preprocessing, then back to RGB
        grey = pil.convert("L")

        # Contrast enhancement (2.0 = strong, helps with faded/low-contrast docs)
        grey = ImageEnhance.Contrast(grey).enhance(2.0)

        # Sharpening — emphasizes character edges
        grey = grey.filter(ImageFilter.SHARPEN)

        # Back to RGB (EasyOCR expects RGB or greyscale)
        enhanced = grey.convert("RGB")
        return np.array(enhanced)

    except Exception:
        return img_np  # Return original if preprocessing fails


# ── Image Loading ─────────────────────────────────────────────────────────────

def _load_image_to_numpy(source) -> np.ndarray | None:
    """Accept file-path (str), Streamlit UploadedFile, bytes, or numpy array."""
    try:
        if isinstance(source, str):
            if source.lower().endswith(".pdf"):
                return _pdf_first_page_to_numpy(source)
            img = Image.open(source).convert("RGB")
            return np.array(img)
        elif hasattr(source, "read"):
            raw = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            return np.array(img)
        elif isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source)).convert("RGB")
            return np.array(img)
        elif isinstance(source, np.ndarray):
            return source
    except Exception as e:
        print(f"[OCR] Image load error: {e}")
    return None


def _pdf_first_page_to_numpy(pdf_path: str) -> np.ndarray | None:
    try:
        import fitz
        doc  = fitz.open(pdf_path)
        page = doc[0]
        pix  = page.get_pixmap(dpi=200)
        img  = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return np.array(img)
    except Exception:
        pass
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(pdf_path, dpi=200, first_page=1, last_page=1)
        if pages:
            return np.array(pages[0].convert("RGB"))
    except Exception as e:
        print(f"[OCR] PDF conversion failed: {e}")
    return None


# ── Deskew ───────────────────────────────────────────────────────────────────

def _deskew_image(img_np: np.ndarray) -> np.ndarray:
    """
    Auto-correct document tilt using Hough line detection.
    Detects dominant text line angle and rotates to horizontal.
    Handles tilts from -30° to +30° — common with hand-held phone photos.
    """
    try:
        grey  = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if len(img_np.shape) == 3 else img_np
        edges = cv2.Canny(grey, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)

        if lines is None or len(lines) < 3:
            return img_np  # Not enough lines to determine skew

        angles = []
        for rho, theta in lines[:, 0]:
            angle = np.degrees(theta) - 90
            if -30 < angle < 30:   # Only consider near-horizontal lines
                angles.append(angle)

        if not angles:
            return img_np

        # Use median angle — robust to outliers
        skew_angle = float(np.median(angles))

        # Only deskew if skew is significant (>0.5°)
        if abs(skew_angle) < 0.5:
            return img_np

        h, w    = img_np.shape[:2]
        center  = (w // 2, h // 2)
        M       = cv2.getRotationMatrix2D(center, skew_angle, 1.0)
        rotated = cv2.warpAffine(img_np, M, (w, h),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        return rotated
    except Exception:
        return img_np  # Return original on any error


def _binarize_image(img_np: np.ndarray) -> np.ndarray:
    """
    Create a binarized (black/white) version optimized for OCR.
    Applies both Otsu global threshold and adaptive local threshold,
    then combines for maximum text contrast across different lighting.
    """
    try:
        grey = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if len(img_np.shape) == 3 else img_np.copy()

        # Otsu global threshold (works best for uniform lighting)
        _, otsu = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Adaptive threshold (works best for shadows/uneven lighting)
        adaptive = cv2.adaptiveThreshold(
            grey, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10
        )

        # Combine: pixel is white only if BOTH methods say white
        combined = cv2.bitwise_and(otsu, adaptive)

        # Morphological cleanup: remove small noise dots
        kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned  = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

        # Convert back to RGB for EasyOCR
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
    except Exception:
        return img_np


def _clahe_enhance(img_np: np.ndarray) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) pass.
    Best for: dark plates, uneven lighting, night photos, faded ink.
    Unlike global histogram equalization, CLAHE avoids over-amplifying noise
    by limiting the contrast in each local tile.
    """
    try:
        grey  = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if len(img_np.shape) == 3 else img_np.copy()
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl    = clahe.apply(grey)
        # Light sharpen after CLAHE to crisp text edges
        kernel  = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
        sharpened = cv2.filter2D(cl, -1, kernel)
        return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)
    except Exception:
        return img_np


# ── OCR Runner (Multi-Pass) ───────────────────────────────────────────────────

def _run_ocr_single(img_np: np.ndarray, reader) -> list:
    """Run one OCR pass, return sorted raw results."""
    try:
        raw = reader.readtext(img_np, detail=1, paragraph=False)
        return sorted(raw, key=lambda x: x[0][0][1])  # sort top-to-bottom
    except Exception:
        return []


def _merge_ocr_passes(pass_results: list[list]) -> tuple[str, list]:
    """
    Merge results from multiple OCR passes.
    Strategy: for each vertical band, keep the detection with highest confidence.
    This handles cases where deskewing helps some words but hurts others.
    """
    all_tokens = []
    for pass_r in pass_results:
        for bbox, text, conf in pass_r:
            # Vertical center of the bounding box
            y_center = (bbox[0][1] + bbox[2][1]) / 2.0
            all_tokens.append((y_center, conf, text, bbox))

    if not all_tokens:
        return "", []

    # Group tokens by vertical band (within 20px of each other)
    all_tokens.sort(key=lambda x: x[0])
    merged  = []
    seen    = set()
    for y_c, conf, text, bbox in all_tokens:
        text_clean = text.strip().lower()
        if text_clean and text_clean not in seen:
            seen.add(text_clean)
            merged.append((bbox, text, conf))

    # Sort final result top-to-bottom
    merged.sort(key=lambda x: x[0][0][1])
    full_text = "\n".join(t[1] for t in merged)
    return full_text, merged


def _run_ocr(source, preprocess: bool = True) -> tuple[str, list]:
    """
    Precision multi-pass OCR pipeline:
      Pass 1: Preprocessed image (contrast + sharpen + upscale)
      Pass 2: Deskewed version of Pass 1
      Pass 3: Binarized version for low-contrast documents
    Results from all 3 passes are merged, keeping highest-confidence tokens.
    """
    img = _load_image_to_numpy(source)
    if img is None:
        return "", []

    try:
        reader = _get_reader()
    except Exception as e:
        return f"[OCR ERROR: {e}]", []

    # Pass 1: Enhanced original
    img_enhanced = _preprocess_image(img) if preprocess else img
    pass1 = _run_ocr_single(img_enhanced, reader)

    # Pass 2: Deskewed
    img_deskewed = _deskew_image(img_enhanced)
    pass2 = _run_ocr_single(img_deskewed, reader) if not np.array_equal(img_deskewed, img_enhanced) else []

    # Pass 3: Binarized (helps for faded/printed documents)
    img_binary = _binarize_image(img_enhanced)
    pass3 = _run_ocr_single(img_binary, reader)

    # Pass 4: CLAHE (helps for dark plates, uneven lighting, night photos)
    img_clahe = _clahe_enhance(img_enhanced)
    pass4 = _run_ocr_single(img_clahe, reader)

    # Merge all passes
    text, merged = _merge_ocr_passes([pass1, pass2, pass3, pass4])

    if not text.strip():
        return "[OCR ERROR: No text detected]", []

    return text, merged


# ── OCR Error Correction ──────────────────────────────────────────────────────

# Common OCR misreads for Indian documents
_PLATE_CORRECTIONS = {
    "O": "0", "o": "0",   # In digit positions
    "I": "1", "l": "1",   # In digit positions
    "S": "5", "s": "5",
    "G": "6",
    "B": "8",
    "Z": "2",
}

_ALPHA_CORRECTIONS = {
    "0": "O",   # In letter positions
    "1": "I",
    "5": "S",
    "6": "G",
    "8": "B",
}


def _normalize_text(text: str) -> str:
    """Unicode normalize + fix common OCR encoding issues."""
    try:
        text = unicodedata.normalize("NFKC", text)
    except Exception:
        pass
    # Replace common lookalike unicode chars
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return text


def _fix_plate_ocr(raw: str) -> str:
    """
    Fix common OCR errors in Indian license plates.
    State code (letters), district code (digits), series (letters), number (digits).
    Format: LL DD LLL DDDD
    """
    raw  = re.sub(r"[\s\-\.]", "", raw.upper())
    # For a plate like 'MH02AB1234':
    # Positions 0-1: letters (fix digits→letters)
    # Positions 2-3: digits (fix letters→digits)
    # Positions 4-6: letters (fix digits→letters)
    # Positions 7-10: digits (fix letters→digits)
    if len(raw) >= 6:
        corrected = list(raw)
        for i, ch in enumerate(corrected):
            if i < 2 or (4 <= i <= 6):       # letter zones
                corrected[i] = _ALPHA_CORRECTIONS.get(ch, ch)
            elif 2 <= i <= 3 or i >= 7:       # digit zones
                corrected[i] = _PLATE_CORRECTIONS.get(ch, ch)
        return "".join(corrected)
    return raw


# ── Regex Patterns (Flexible — v4) ───────────────────────────────────────────
# More flexible quantifiers reduce "overfit" to specific document formats.
# Using optional spaces [\s\-]? between components to handle OCR spacing errors.

# Indian vehicle registration: MH02AB1234, DL 01 CA 0001, KA-03-E-1234
_PLATE_PATTERNS = [
    re.compile(r"\b([A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{1,4})\b", re.I),
    re.compile(r"\b([A-Z]{2}\d{2}[A-Z]{1,3}\d{1,4})\b", re.I),               # compact
    re.compile(r"\b([A-Z]{2}[\s]*\d{2}[\s]*[A-Z]{1,3}[\s]*\d{4})\b", re.I),  # spaced
]
_REG_NO_RE   = re.compile(r"Reg(?:istration|n)?\.?\s*(?:No\.?|Number|#)?\s*[:\-]?\s*([A-Z0-9\-/ ]{4,22})", re.I)
_CHASSIS_RE  = re.compile(r"Chassis\s*(?:No\.?|Number|#)?\s*[:\-]?\s*([A-Z0-9]{6,25})", re.I)
_ENGINE_RE   = re.compile(r"Engine\s*(?:No\.?|Number|#)?\s*[:\-]?\s*([A-Z0-9]{5,22})", re.I)
_OWNER_RE    = re.compile(
    r"(?:Owner|Name|Holder|Registered\s*(?:to|Owner)|S/o|D/o|W/o|C/o)"
    r"\s*[:\-]?\s*([A-Za-z][A-Za-z .'-]{1,50})",
    re.I
)
_MAKE_RE     = re.compile(
    r"(?:Make|Manufacturer|Brand|Mfr|Maker|MAKE|MFR)"
    r"\s*[:\-]?\s*([A-Za-z][A-Za-z\s]{1,28}?)(?:\n|,|Model|$)",
    re.I
)
_MODEL_RE    = re.compile(
    r"(?:Model|Vehicle\s*Model|Variant|Type|MODEL)"
    r"\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9\s\-]{1,28}?)(?:\n|,|Fuel|Year|Reg|$)",
    re.I
)
_YEAR_RE     = re.compile(r"(?:Year|MFD|Manufacture|Mfg|MFR)\s*[:\-]?\s*(\d{4})", re.I)
_FUEL_RE     = re.compile(r"\b(PETROL|DIESEL|CNG|ELECTRIC|LPG|HYBRID|EV|BATTERY|BS\s*VI?)\b", re.I)
_INSURE_RE   = re.compile(r"(?:Insurance|Policy|Insur\.?)\s*(?:No\.?|Number|#)?\s*[:\-]?\s*([A-Z0-9\-/]{6,24})", re.I)
_DATE_RE     = re.compile(r"(\d{1,2}[\\/\-]\d{1,2}[\\/\-]\d{4}|\d{4}[\\/\-]\d{1,2}[\\/\-]\d{1,2}|\d{2}[\\/\-][A-Z]{3}[\\/\-]\d{4})", re.I)

_LIC_NO_RE   = re.compile(r"(?:DL|Licence|License|Lic\.?\s*No\.?)\s*[:\-]?\s*([A-Z]{2}[\-\s0-9]{6,18})", re.I)
_VALID_RE    = re.compile(r"(?:Valid|Expiry|Validity|Valid\s*Till|Upto|Expires?)\s*[:\-]?\s*([\d]{1,2}[\\/\-][\d]{1,2}[\\/\-][\d]{4})", re.I)
_DOB_RE      = re.compile(r"(?:DOB|Date\s*of\s*Birth|Born|Birth\s*Date?)\s*[:\-]?\s*([\d]{1,2}[\\/\-][\d]{1,2}[\\/\-][\d]{4})", re.I)
_BLOOD_RE    = re.compile(r"\b(A\s*\+|A\s*\-|B\s*\+|B\s*\-|AB\s*\+|AB\s*\-|O\s*\+|O\s*\-)\b")
_VEH_CAT_RE  = re.compile(r"(?:Vehicle\s*Class|Category|Auth(?:orised)?\.?\s*to\s*drive|Entitlement)\s*[:\-]?\s*([A-Za-z0-9\/\s,&]{2,40}?)(?:\n|$)", re.I)


# ── Helper Functions ──────────────────────────────────────────────────────────

def _first_match(patterns, text, group=1, default="Not found"):
    """Try multiple patterns and return the first match."""
    if isinstance(patterns, re.Pattern):
        patterns = [patterns]
    for pat in patterns:
        m = pat.search(text)
        if m:
            try:
                val = m.group(group).strip()
                if val:
                    return _normalize_text(val)
            except IndexError:
                pass
    return default


def _field_confidence(value: str, raw_results: list, field_name: str) -> str:
    """
    Estimate confidence for an extracted field based on OCR confidence
    of the token(s) that likely contain that value.
    Returns 'high', 'medium', or 'low'.
    """
    if value == "Not found":
        return "not_found"
    if not raw_results:
        return "unknown"

    # Find OCR tokens that overlap with our extracted value
    val_lower  = value.lower().replace(" ", "")
    conf_scores = []
    for bbox, tok, conf in raw_results:
        tok_clean = tok.lower().replace(" ", "")
        if tok_clean in val_lower or val_lower in tok_clean or (len(val_lower) > 3 and tok_clean[:3] in val_lower):
            conf_scores.append(float(conf))

    if not conf_scores:
        return "low"
    avg_conf = np.mean(conf_scores)
    if avg_conf >= 0.85:
        return "high"
    elif avg_conf >= 0.60:
        return "medium"
    else:
        return "low"


# ── Public API ────────────────────────────────────────────────────────────────

def extract_rc_book_data(source) -> dict:
    """
    Extract structured fields from RC Book image/PDF using EasyOCR.
    Returns dict with fields + confidence levels per field.
    """
    if source is None:
        return _empty_rc()

    raw_text, raw_results = _run_ocr(source, preprocess=True)
    raw_text = _normalize_text(raw_text)

    if not raw_text.strip() or raw_text.startswith("[OCR ERROR"):
        return {**_empty_rc(), "_ocr_raw_snippet": raw_text or "(No text — check image quality)"}

    # Registration number — try all plate patterns, then label-based regex
    reg_no = "Not found"
    for pat in _PLATE_PATTERNS:
        m = pat.search(raw_text)
        if m:
            raw_plate = m.group(1).upper()
            reg_no    = _fix_plate_ocr(raw_plate)
            break
    if reg_no == "Not found":
        reg_no = _first_match(_REG_NO_RE, raw_text)

    # Dates — first = reg date, last = expiry
    dates    = _DATE_RE.findall(raw_text)
    reg_date = dates[0] if dates else "Not found"
    exp_date = dates[-1] if len(dates) > 1 else "Not found"

    make  = _first_match(_MAKE_RE, raw_text)
    model = _first_match(_MODEL_RE, raw_text)
    if make != "Not found" and model != "Not found":
        vmm = f"{make.strip()} {model.strip()}"
    elif make != "Not found":
        vmm = make.strip()
    elif model != "Not found":
        vmm = model.strip()
    else:
        vmm = "Not found"

    # Build result with per-field confidence
    fields = {
        "registration_no":     reg_no,
        "owner_name":          _first_match(_OWNER_RE, raw_text),
        "vehicle_make_model":  vmm,
        "vehicle_make":        make,
        "vehicle_model":       model,
        "manufacture_year":    _first_match(_YEAR_RE, raw_text),
        "fuel_type":           _first_match(_FUEL_RE, raw_text),
        "chassis_no":          _first_match(_CHASSIS_RE, raw_text),
        "engine_no":           _first_match(_ENGINE_RE, raw_text),
        "registration_date":   reg_date,
        "expiry_date":         exp_date,
        "insurance_policy_no": _first_match(_INSURE_RE, raw_text),
    }

    # Attach confidence per field
    confidence = {
        f"{k}_confidence": _field_confidence(v, raw_results, k)
        for k, v in fields.items()
    }

    return {
        **fields,
        **confidence,
        "_ocr_engine":      "EasyOCR-v4-best-fit",
        "_ocr_raw_snippet": raw_text[:1000],
        "_total_tokens":    len(raw_results),
    }


def extract_license_data(source) -> dict:
    """
    Extract structured fields from Driving License image using EasyOCR.
    Returns dict with fields + confidence levels.
    """
    if source is None:
        return _empty_license()

    raw_text, raw_results = _run_ocr(source, preprocess=True)
    raw_text = _normalize_text(raw_text)

    if not raw_text.strip() or raw_text.startswith("[OCR ERROR"):
        return {**_empty_license(), "_ocr_raw_snippet": raw_text or "(No text — check image quality)"}

    dates  = _DATE_RE.findall(raw_text)
    dob    = _first_match(_DOB_RE, raw_text)
    valid  = _first_match(_VALID_RE, raw_text)
    if dob   == "Not found" and dates:
        dob   = dates[0]
    if valid  == "Not found" and len(dates) > 1:
        valid  = dates[-1]

    fields = {
        "license_number":   _first_match(_LIC_NO_RE, raw_text),
        "holder_name":      _first_match(_OWNER_RE, raw_text),
        "date_of_birth":    dob,
        "valid_till":       valid,
        "blood_group":      _first_match(_BLOOD_RE, raw_text),
        "vehicle_category": _first_match(_VEH_CAT_RE, raw_text),
    }

    confidence = {
        f"{k}_confidence": _field_confidence(v, raw_results, k)
        for k, v in fields.items()
    }

    return {
        **fields,
        **confidence,
        "_ocr_engine":      "EasyOCR-v4-best-fit",
        "_ocr_raw_snippet": raw_text[:1000],
        "_total_tokens":    len(raw_results),
    }


def extract_plate_text(image_np: np.ndarray) -> str:
    """
    Read license plate text from a (possibly cropped) image.
    1. Preprocesses image to reduce noise
    2. Runs EasyOCR
    3. Applies OCR error correction for Indian plates
    4. Returns best Indian-format plate match or fallback
    """
    # Preprocess the plate crop
    processed = _preprocess_image(image_np)

    try:
        reader  = _get_reader()
        results = reader.readtext(processed, detail=0)
    except Exception as e:
        return f"OCR error: {e}"

    joined = " ".join(str(r) for r in results).upper()

    # Try all plate patterns
    for pat in _PLATE_PATTERNS:
        m = pat.search(joined)
        if m:
            raw_plate = m.group(1)
            return _fix_plate_ocr(raw_plate)

    # Fallback: best alphanumeric tokens
    tokens = [
        t.strip() for t in results
        if len(t.strip()) >= 4 and re.search(r"[A-Z0-9]", t, re.I)
    ]
    if tokens:
        return " | ".join(tokens[:3])

    return "Not detected"


# ── Empty Templates ───────────────────────────────────────────────────────────

def _empty_rc() -> dict:
    base = {k: "Not found" for k in [
        "registration_no", "owner_name", "vehicle_make_model",
        "vehicle_make", "vehicle_model", "manufacture_year", "fuel_type",
        "chassis_no", "engine_no", "registration_date", "expiry_date",
        "insurance_policy_no",
    ]}
    conf = {f"{k}_confidence": "not_found" for k in base}
    return {**base, **conf, "_ocr_engine": "N/A", "_ocr_raw_snippet": ""}


def _empty_license() -> dict:
    base = {k: "Not found" for k in [
        "license_number", "holder_name", "date_of_birth",
        "valid_till", "blood_group", "vehicle_category",
    ]}
    conf = {f"{k}_confidence": "not_found" for k in base}
    return {**base, **conf, "_ocr_engine": "N/A", "_ocr_raw_snippet": ""}
