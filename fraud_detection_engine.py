"""
Fraud Detection Engine — v1
============================
Multi-algorithm pipeline to detect AI-generated, stock, edited,
or fraudulently manipulated vehicle images submitted for insurance claims.

7 Independent Fraud Signals:
  1. ELA   — Error Level Analysis (JPEG recompression artifacts)
  2. FFT   — Spectral Analysis (GAN grid artifacts, AI periodic noise)
  3. NOISE — Noise Residual (AI images unnaturally smooth)
  4. EXIF  — Metadata Audit (missing camera/GPS/timestamp)
  5. COLOR — Statistical Moments (AI color distribution signatures)
  6. EDGE  — Laplacian Uniformity (real damage = chaotic edges)
  7. COPY  — Copy-Move Detection (duplicate pasted regions)

Final verdict = weighted ensemble → AUTHENTIC / SUSPICIOUS / FRAUDULENT
"""

import io
import hashlib
import struct
import warnings
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageEnhance
import cv2

warnings.filterwarnings("ignore")

# ── Algorithm Weights ─────────────────────────────────────────────────────────
WEIGHTS = {
    "ela":    0.20,
    "fft":    0.20,
    "noise":  0.15,
    "exif":   0.15,
    "color":  0.10,
    "edge":   0.10,
    "copy":   0.10,
}

# ── Verdict Thresholds (0=clean, 1=certain fraud) ────────────────────────────
THRESH_AUTHENTIC   = 0.30   # score < 0.30 → AUTHENTIC
THRESH_SUSPICIOUS  = 0.55   # 0.30-0.55    → SUSPICIOUS
# score > 0.55                              → FRAUDULENT


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 1 — Error Level Analysis (ELA)
# Detects: JPEG re-saves, copy-paste splicing, digital edits
# Theory:  Re-save a JPEG at known quality → compare pixel-level difference.
#          Edited regions retain their original compression level → different ELA.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_ela(img_pil: Image.Image, quality: int = 92) -> dict:
    """
    ELA — Error Level Analysis.
    Re-compress the image at 'quality' and compute per-pixel difference.
    High mean ELA in localized patches → possible editing/splicing.
    Uniformly high ELA → heavily compressed original (possibly stock).
    """
    try:
        # Convert to RGB JPEG in memory
        buf = io.BytesIO()
        img_rgb = img_pil.convert("RGB")
        img_rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        recompressed = Image.open(buf).convert("RGB")

        # Pixel-level difference
        ela_img = ImageChops.difference(img_rgb, recompressed)
        ela_arr = np.array(ela_img).astype(np.float32)

        # Scale for visibility
        scale        = 10.0
        ela_arr_vis  = np.clip(ela_arr * scale, 0, 255).astype(np.uint8)

        mean_ela     = float(ela_arr.mean())
        std_ela      = float(ela_arr.std())
        max_ela      = float(ela_arr.max())
        # High-ELA patch ratio: fraction of pixels with ELA > 3x mean
        high_patch   = float((ela_arr > max(mean_ela * 3, 15)).mean())

        # Fraud score: higher ELA disparity = more suspicious
        # Natural photos score ~0.1-0.25; edited/AI often >0.4
        score = min(1.0, (mean_ela / 25.0) * 0.5 + (high_patch * 2.0) * 0.5)

        return {
            "score":       round(score, 4),
            "mean_ela":    round(mean_ela, 3),
            "std_ela":     round(std_ela, 3),
            "max_ela":     round(max_ela, 3),
            "high_patch":  round(high_patch, 4),
            "ela_image":   ela_arr_vis,   # numpy array for display
            "note":        (
                "Possible splicing/editing detected" if high_patch > 0.15
                else "Uniform ELA — possibly over-compressed" if mean_ela > 20
                else "ELA normal"
            ),
        }
    except Exception as e:
        return {"score": 0.1, "error": str(e), "ela_image": None}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 2 — FFT Spectral Analysis
# Detects: GAN grid artifacts, AI upscaling patterns, periodic noise
# Theory:  GANs leave characteristic grid-like peaks in the frequency domain.
#          Real photos have smooth 1/f spectral decay; AI images have spikes.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_fft(img_pil: Image.Image) -> dict:
    """
    FFT — Fast Fourier Transform spectral analysis.
    GAN-generated images produce characteristic spectral peaks at regular intervals.
    Also detects: AI upscaling artifacts, CycleGAN checkerboard artifacts.
    """
    try:
        grey  = np.array(img_pil.convert("L")).astype(np.float64)
        h, w  = grey.shape

        # 2D FFT + shift zero-freq to center
        fft2   = np.fft.fft2(grey)
        fshift = np.fft.fftshift(fft2)
        mag    = np.log1p(np.abs(fshift))

        # Normalize 0-1
        mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-9)

        # ── GAN grid peak detection ────────────────────────────────────────────
        # Compute radial power spectrum
        cy, cx  = h // 2, w // 2
        y_grid, x_grid = np.ogrid[:h, :w]
        radii   = np.sqrt((y_grid - cy)**2 + (x_grid - cx)**2).astype(int)
        max_r   = min(cy, cx)
        radial_profile = np.array([
            mag_norm[radii == r].mean() if (radii == r).any() else 0
            for r in range(max_r)
        ])

        # Check for periodic peaks (GAN artifacts = regular spikes)
        if len(radial_profile) > 10:
            profile_diff  = np.diff(radial_profile)
            peak_count    = int(np.sum(profile_diff > profile_diff.std() * 2))
        else:
            peak_count = 0

        # Center cross suppression — natural image energy in corners
        center_energy  = mag_norm[cy-h//8:cy+h//8, cx-w//8:cx+w//8].mean()
        corner_energy  = (
            mag_norm[:h//8, :w//8].mean() +
            mag_norm[-h//8:, -w//8:].mean()
        ) / 2.0
        energy_ratio   = float(center_energy / (corner_energy + 1e-9))

        # AI images tend to have very high center energy (low spatial frequency)
        # and periodic peaks → high score
        score_peaks  = min(1.0, peak_count / 20.0)
        score_energy = min(1.0, max(0.0, (energy_ratio - 5.0) / 15.0))
        score        = score_peaks * 0.6 + score_energy * 0.4

        # Visual: colored FFT map
        fft_vis = (mag_norm * 255).astype(np.uint8)
        fft_color = cv2.applyColorMap(fft_vis, cv2.COLORMAP_JET)

        return {
            "score":        round(score, 4),
            "peak_count":   peak_count,
            "energy_ratio": round(energy_ratio, 3),
            "fft_image":    fft_color,   # BGR numpy for display
            "note":         (
                f"GAN spectral peaks detected ({peak_count})" if peak_count > 8
                else "Abnormal frequency distribution" if energy_ratio > 15
                else "FFT spectrum normal"
            ),
        }
    except Exception as e:
        return {"score": 0.1, "error": str(e), "fft_image": None}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 3 — Noise Residual Analysis
# Detects: AI-generated images (too smooth), over-denoised stock photos
# Theory:  Real camera images have sensor noise (grain). AI images lack it.
#          We high-pass filter to isolate noise and measure its std dev.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_noise(img_pil: Image.Image) -> dict:
    """
    Noise Residual Analysis using high-pass filter.
    Real DSLR/phone camera images: noise σ typically 2-8.
    AI-generated / heavily denoised stock: noise σ < 1.5.
    Heavily compressed real images: σ > 12.
    """
    try:
        grey   = np.array(img_pil.convert("L")).astype(np.float32)

        # High-pass filter: subtract Gaussian blur to isolate noise
        blurred = cv2.GaussianBlur(grey, (7, 7), 1.5)
        noise   = grey - blurred

        noise_mean  = float(np.mean(np.abs(noise)))
        noise_std   = float(np.std(noise))
        noise_kurt  = float(_kurtosis(noise.flatten()))

        # Too smooth: AI image (std < 1.5)
        # Too noisy: compressed real image (std > 15)
        # Natural range: 2.0 - 8.0
        if noise_std < 1.5:
            score = min(1.0, (1.5 - noise_std) / 1.5)   # Very smooth → fraudulent
            note  = f"Unnaturally smooth — possible AI generation (σ={noise_std:.2f})"
        elif noise_std > 15:
            score = min(1.0, (noise_std - 15) / 20)      # Extreme noise → suspect
            note  = f"Extreme noise — possible screenshot/low quality (σ={noise_std:.2f})"
        else:
            score = 0.05
            note  = f"Natural camera noise (σ={noise_std:.2f})"

        # Noise visualization
        noise_vis = np.clip(noise * 5 + 128, 0, 255).astype(np.uint8)
        noise_color = cv2.applyColorMap(noise_vis, cv2.COLORMAP_VIRIDIS)

        return {
            "score":       round(score, 4),
            "noise_std":   round(noise_std, 3),
            "noise_mean":  round(noise_mean, 3),
            "kurtosis":    round(noise_kurt, 3),
            "noise_image": noise_color,
            "note":        note,
        }
    except Exception as e:
        return {"score": 0.1, "error": str(e), "noise_image": None}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 4 — EXIF Metadata Audit
# Detects: Stock photos, downloaded images, screenshots, AI outputs
# Theory:  Real claim photos have GPS, camera model, timestamp. Stock/AI lack them.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_exif(img_pil: Image.Image) -> dict:
    """
    EXIF Metadata Audit.
    Checks for: camera make/model, GPS coordinates, original datetime,
    software tag (Photoshop/GIMP = red flag), thumbnail match.
    """
    try:
        exif_raw  = img_pil._getexif() if hasattr(img_pil, "_getexif") else None
        exif_data = exif_raw or {}

        # EXIF tag IDs
        TAG_MAKE        = 271
        TAG_MODEL       = 272
        TAG_SOFTWARE    = 305
        TAG_DATETIME    = 306
        TAG_GPS         = 34853
        TAG_FLASH       = 37385

        has_camera   = TAG_MAKE in exif_data or TAG_MODEL in exif_data
        has_datetime = TAG_DATETIME in exif_data
        has_gps      = TAG_GPS in exif_data
        software     = str(exif_data.get(TAG_SOFTWARE, "")).lower()

        # Red flag software signatures
        edit_software = any(s in software for s in [
            "photoshop", "gimp", "lightroom", "capture one",
            "affinity", "pixelmator", "paint.net", "stable diffusion",
            "midjourney", "dall-e", "ai", "generator",
        ])

        flags    = []
        penalty  = 0.0

        if not has_camera:
            penalty += 0.25
            flags.append("No camera model (stock/screenshot/AI likely)")
        if not has_datetime:
            penalty += 0.20
            flags.append("No original timestamp")
        if not has_gps:
            penalty += 0.10
            flags.append("No GPS data (location not verified)")
        if edit_software:
            penalty += 0.35
            flags.append(f"Editing software detected: {software}")
        if not exif_data:
            penalty += 0.30
            flags.append("No EXIF at all — typical of screenshots/downloads")

        score = min(1.0, penalty)

        return {
            "score":         round(score, 4),
            "has_camera":    has_camera,
            "has_datetime":  has_datetime,
            "has_gps":       has_gps,
            "edit_software": edit_software,
            "software_tag":  software or "none",
            "exif_count":    len(exif_data),
            "flags":         flags,
            "note":          "; ".join(flags) if flags else "EXIF data looks authentic",
        }
    except Exception as e:
        return {"score": 0.3, "error": str(e), "flags": ["EXIF read failed"]}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 5 — Color Statistics (Kurtosis / Skewness)
# Detects: AI-generated images, synthetic renders, color-graded stock
# Theory:  Real photos follow approximate Gaussian in each color channel.
#          AI models like DALL-E/Stable Diffusion produce overly saturated,
#          low-kurtosis distributions with specific skewness patterns.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_color_stats(img_pil: Image.Image) -> dict:
    """
    Color Statistical Moments Analysis.
    Computes mean, std, skewness, kurtosis per R/G/B channel.
    AI images tend to have: low kurtosis (flat distribution), high saturation std.
    """
    try:
        arr     = np.array(img_pil.convert("RGB")).astype(np.float32)
        channels = {"R": arr[:,:,0], "G": arr[:,:,1], "B": arr[:,:,2]}

        stats = {}
        suspicion = 0.0

        for ch, data in channels.items():
            flat     = data.flatten()
            mean_c   = float(np.mean(flat))
            std_c    = float(np.std(flat))
            skew_c   = float(_skewness(flat))
            kurt_c   = float(_kurtosis(flat))
            stats[ch] = {"mean": round(mean_c,2), "std": round(std_c,2),
                         "skew": round(skew_c,3), "kurt": round(kurt_c,3)}

            # AI images: kurtosis often < -0.5 (platykurtic = flat distribution)
            if kurt_c < -0.5:
                suspicion += 0.15
            # Extreme skewness (>2 or <-2) in real photos is uncommon
            if abs(skew_c) > 2.5:
                suspicion += 0.10

        # Saturation analysis
        hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        sat_std  = float(np.std(hsv[:,:,1]))
        sat_mean = float(np.mean(hsv[:,:,1]))

        # Overly saturated = render/AI; very low sat = greyscale manipulation
        if sat_std < 20 and sat_mean > 150:
            suspicion += 0.20   # Uniform high saturation → render
        if sat_mean > 200:
            suspicion += 0.15   # Impossibly saturated → AI

        score = min(1.0, suspicion)

        return {
            "score":    round(score, 4),
            "channels": stats,
            "sat_mean": round(sat_mean, 2),
            "sat_std":  round(sat_std, 2),
            "note":     (
                "Uniform/AI-style saturation detected" if sat_std < 20 and sat_mean > 150
                else "Color distribution normal"
            ),
        }
    except Exception as e:
        return {"score": 0.1, "error": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 6 — Edge Uniformity (Laplacian)
# Detects: AI renders, CGI images, stock perfect-condition photos
# Theory:  Real damage photos have chaotic, irregular edges (deformations, rust,
#          scratches). AI-generated and stock images have smooth, regular edges.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_edge_uniformity(img_pil: Image.Image) -> dict:
    """
    Laplacian-based Edge Uniformity Analysis.
    Real vehicle damage: high local variance of edge response.
    AI/stock: smooth edges, regular structure → low local variance.
    """
    try:
        grey    = np.array(img_pil.convert("L")).astype(np.float32)
        lap     = cv2.Laplacian(grey, cv2.CV_64F)

        # Divide into 4x4 grid and compute local edge variance
        h, w    = lap.shape
        grid_h  = h // 4
        grid_w  = w // 4
        patch_vars = []

        for r in range(4):
            for c in range(4):
                patch = lap[r*grid_h:(r+1)*grid_h, c*grid_w:(c+1)*grid_w]
                patch_vars.append(float(np.var(patch)))

        # Real image: high inter-patch variance (different regions have different textures)
        inter_patch_var = float(np.var(patch_vars))
        mean_lap_var    = float(np.mean(patch_vars))
        overall_blur    = float(np.var(lap))

        # Very uniform patches → AI/stock (everything equally sharp or blurry)
        uniformity_score = min(1.0, max(0.0, 1.0 - inter_patch_var / (np.mean(patch_vars)**2 + 1e-9) * 0.01))

        # Overall blur check — AI images often suspiciously sharp
        sharpness = min(1.0, overall_blur / 5000.0)

        score = uniformity_score * 0.7 + (1.0 - sharpness) * 0.3

        return {
            "score":           round(score, 4),
            "inter_patch_var": round(inter_patch_var, 2),
            "mean_lap_var":    round(mean_lap_var, 2),
            "overall_blur":    round(overall_blur, 2),
            "note": (
                "Suspiciously uniform edge texture — possible AI/render" if uniformity_score > 0.6
                else "Edge texture looks natural"
            ),
        }
    except Exception as e:
        return {"score": 0.1, "error": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL 7 — Copy-Move Detection (Block Hash Matching)
# Detects: Duplicate regions pasted to hide or fabricate damage
# Theory:  Fraudsters copy a clean vehicle part and paste over damage,
#          or copy a damaged part multiple times to inflate the claim.
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_copy_move(img_pil: Image.Image, block_size: int = 32, threshold: int = 8) -> dict:
    """
    Copy-Move Detection using perceptual block hashing.
    Divides image into overlapping blocks and finds near-duplicate pairs.
    High count of near-duplicate non-adjacent blocks → copy-move forgery.
    """
    try:
        grey    = np.array(img_pil.convert("L").resize((256, 256))).astype(np.uint8)
        h, w    = grey.shape
        blocks  = {}
        matches = 0

        stride  = block_size // 2  # 50% overlap

        for r in range(0, h - block_size + 1, stride):
            for c in range(0, w - block_size + 1, stride):
                patch = grey[r:r+block_size, c:c+block_size]
                # DCT-based perceptual hash (similar to pHash)
                patch_f  = np.float32(patch)
                dct_block = cv2.dct(patch_f)
                dct_small = dct_block[:8, :8]
                median_v  = float(np.median(dct_small))
                phash     = tuple((dct_small > median_v).flatten().tolist())

                if phash in blocks:
                    # Check that the match isn't adjacent (same region)
                    prev_r, prev_c = blocks[phash]
                    dist = abs(r - prev_r) + abs(c - prev_c)
                    if dist > block_size * 2:
                        matches += 1
                else:
                    blocks[phash] = (r, c)

        # Normalize: >10 significant matches is highly suspicious
        score = min(1.0, matches / 15.0)

        return {
            "score":        round(score, 4),
            "match_count":  matches,
            "blocks_total": len(blocks),
            "note": (
                f"⚠️ Copy-move forgery detected ({matches} duplicate regions)" if matches >= 5
                else f"{matches} near-duplicate blocks (normal variation)" if matches > 0
                else "No copy-move detected"
            ),
        }
    except Exception as e:
        return {"score": 0.0, "error": str(e), "match_count": 0}


# ═══════════════════════════════════════════════════════════════════════════════
# Utility: Statistical Moments (pure numpy — no scipy dependency)
# ═══════════════════════════════════════════════════════════════════════════════

def _skewness(arr: np.ndarray) -> float:
    n    = len(arr)
    if n < 3:
        return 0.0
    mean = arr.mean()
    std  = arr.std()
    if std < 1e-9:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 3))


def _kurtosis(arr: np.ndarray) -> float:
    n    = len(arr)
    if n < 4:
        return 0.0
    mean = arr.mean()
    std  = arr.std()
    if std < 1e-9:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 4) - 3.0)  # excess kurtosis


# ═══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE — Run All 7 Signals + Weighted Verdict
# ═══════════════════════════════════════════════════════════════════════════════

def run_fraud_detection(image_source) -> dict:
    """
    Full fraud detection pipeline. Accepts PIL Image, numpy array, bytes, or file path.

    Returns:
        {
            "verdict":      "AUTHENTIC" | "SUSPICIOUS" | "FRAUDULENT",
            "final_score":  float 0-1,
            "confidence":   float 0-100%,
            "signals":      { ela, fft, noise, exif, color, edge, copy },
            "risk_factors": list of triggered flags,
            "ela_image":    numpy array (for display),
            "fft_image":    numpy array (for display),
            "noise_image":  numpy array (for display),
        }
    """
    # Normalize to PIL Image
    if isinstance(image_source, np.ndarray):
        img_pil = Image.fromarray(cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB) if image_source.shape[2] == 3 else image_source)
    elif isinstance(image_source, (bytes, bytearray)):
        img_pil = Image.open(io.BytesIO(image_source))
    elif hasattr(image_source, "read"):
        img_pil = Image.open(image_source)
        if hasattr(image_source, "seek"):
            image_source.seek(0)
    elif isinstance(image_source, str):
        img_pil = Image.open(image_source)
    elif isinstance(image_source, Image.Image):
        img_pil = image_source
    else:
        return {"verdict": "ERROR", "final_score": 0.5, "error": "Unknown input type"}

    # Ensure RGB
    if img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB")

    # ── Run all 7 signals ─────────────────────────────────────────────────────
    signals = {
        "ela":   analyze_ela(img_pil),
        "fft":   analyze_fft(img_pil),
        "noise": analyze_noise(img_pil),
        "exif":  analyze_exif(img_pil),
        "color": analyze_color_stats(img_pil),
        "edge":  analyze_edge_uniformity(img_pil),
        "copy":  analyze_copy_move(img_pil),
    }

    # ── Weighted ensemble score ───────────────────────────────────────────────
    final_score = sum(
        WEIGHTS[name] * sig.get("score", 0.0)
        for name, sig in signals.items()
    )

    # ── Image dimensions metadata (apply stock-size penalty before verdict) ───
    w, h = img_pil.size
    std_sizes = {(640,480),(1280,720),(1920,1080),(3840,2160),(800,600),(1024,768),(2048,1536)}
    is_stock_size = (w, h) in std_sizes or (h, w) in std_sizes

    # ── Collect risk factors ──────────────────────────────────────────────────
    risk_factors = []
    for name, sig in signals.items():
        if sig.get("score", 0) > 0.3:
            note = sig.get("note") or sig.get("flags", [""])
            if isinstance(note, list):
                risk_factors.extend(note)
            elif note:
                risk_factors.append(note)

    if is_stock_size:
        risk_factors.append(f"Standard stock/template resolution ({w}×{h})")
        final_score += 0.05

    final_score = round(min(1.0, max(0.0, final_score)), 4)

    # ── Verdict (computed AFTER all score adjustments) ────────────────────────
    if final_score < THRESH_AUTHENTIC:
        verdict    = "AUTHENTIC"
        confidence = round((1.0 - final_score / THRESH_AUTHENTIC) * 100, 1)
    elif final_score < THRESH_SUSPICIOUS:
        verdict    = "SUSPICIOUS"
        confidence = round(((final_score - THRESH_AUTHENTIC) / (THRESH_SUSPICIOUS - THRESH_AUTHENTIC)) * 100, 1)
    else:
        verdict    = "FRAUDULENT"
        confidence = round(((final_score - THRESH_SUSPICIOUS) / (1.0 - THRESH_SUSPICIOUS)) * 100, 1)

    return {
        "verdict":       verdict,
        "final_score":   final_score,
        "confidence":    confidence,
        "signals":       signals,
        "risk_factors":  list(set(risk_factors)),
        "image_size":    (w, h),
        "is_stock_size": is_stock_size,
        # Convenience: pull visualizations to top level
        "ela_image":     signals["ela"].get("ela_image"),
        "fft_image":     signals["fft"].get("fft_image"),
        "noise_image":   signals["noise"].get("noise_image"),
    }


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else r"d:\probleam\damages .jpeg"
    print(f"\n[Fraud Engine] Testing on: {path}")
    result = run_fraud_detection(path)
    print(f"  Verdict    : {result['verdict']}")
    print(f"  Score      : {result['final_score']}")
    print(f"  Confidence : {result['confidence']}%")
    print(f"  Risk Flags : {result['risk_factors']}")
    print("\n  Signal breakdown:")
    for name, sig in result["signals"].items():
        print(f"    [{name.upper():6s}] score={sig.get('score',0):.3f} | {sig.get('note','')}")
