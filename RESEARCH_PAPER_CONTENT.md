# ClaimSight AI — Research Paper Content
## Comprehensive Multi-Modal Insurance Fraud Detection System for Indian Vehicles

---

> **IMPORTANT:** This document contains all structured content needed for writing the research paper:
> system overview, agent workflows, datasets, input/output specs, mathematical equations,
> flowcharts, pros/cons, and what problems were resolved.

---

## 1. Abstract / Project Overview

**ClaimSight AI** is an end-to-end, multi-modal, AI-powered vehicle insurance claim adjudication
system that automates fraud detection for the Indian automobile insurance domain. The system
integrates five specialized intelligent agents — Computer Vision (YOLO), Image Forensics
(7-Signal), OCR (EasyOCR + Regex), Hybrid RAG (LSRRF), and Tabular ML (XGBoost + LightGBM)
— into a unified decision engine that produces a real-time trust score, claim verdict, and
forensic report.

**Domain:** Indian Vehicle Insurance Claim Verification
**Key Innovation:** Multi-agent fusion with cross-modal discrepancy detection + 7-signal image
forensics + LSRRF hybrid RAG
**Deployment Stack:** Streamlit · Python 3.11 · YOLOv8 · EasyOCR · XGBoost · LightGBM · TF-IDF · OpenCV

---

## 2. Problem Statement

Indian motor insurance fraud costs the industry an estimated **Rs. 30,000–45,000 crores annually**
(IRDAI data). Key fraud types include:

- Submitting AI-generated or stock images of damage
- Using a different vehicle's registration document
- Swapping license plates between vehicles
- Copy-moving image patches to fabricate damage
- Filing claims for pre-existing damage as fresh accidents
- Using commercial vehicles under private passenger policies

Traditional claim processing relies on manual inspection, which is:

- Slow (3–7 days average settlement time)
- Prone to human error and bias
- Ineffective against sophisticated digital manipulation
- Unable to cross-validate across multiple evidence channels simultaneously

---

## 3. System Architecture Overview

```
USER INPUT
    │
    ├── Damage Photo (JPEG/PNG)
    ├── RC Book Document (JPEG/PNG)
    └── Claim Statement (Free Text)
             │
             ▼
┌────────────────────────────────────────────────────────────┐
│                   ClaimSight AI Engine                     │
│                                                            │
│  Stage 1: Background Removal (U2Net / GrabCut)             │
│       │                                                    │
│  Stage 2: Dual-Model Vehicle Detection                     │
│       │    ├── Custom YOLOv8n (Indian vehicles, 3.01M)     │
│       │    └── YOLOv8n COCO (cross-validation + IoU dedup) │
│       │                                                    │
│  Stage 3: Damage Detection (YOLOv8s, 8% dual-pass ROI)     │
│  Stage 4: License Plate Detection (3-level fallback)       │
│       │    ├── HSV Color Classification                    │
│       │    └── EasyOCR + CLAHE                             │
│  Stage 5: RC Book OCR (3-pass multi-variant)               │
│  Stage 6: 7-Signal Image Forensics                         │
│       │    └── ELA · FFT · Noise · EXIF · Color · Edge · Copy-Move
│  Stage 7: LSRRF Hybrid RAG Retrieval                       │
│  Stage 8: Tabular ML Fraud Score (XGBoost + LightGBM)      │
│                                                            │
│       ▼                                                    │
│  Multi-Source Adjudication Engine                          │
│       └── 6 Discrepancy Checks + Trust Score              │
└────────────────────────────────────────────────────────────┘
             │
             ▼
    FINAL OUTPUT: Verdict · Trust Score · Report · Annotated Image
```

### System Architecture Flowchart (Mermaid)

```mermaid
flowchart TD
    A["User Input\n(Photo / Live Cam + RC Book + Claim Statement)"] --> B["Stage 1: Background Removal\nU2Net rembg / GrabCut"]
    B --> C["Stage 2: Dual-Model Vehicle Detection\nCustom YOLOv8n (Indian) + YOLOv8n (COCO)"]
    C --> D["Stage 3: Damage Detection\nYOLOv8s Damage (Dual-Pass Cropped ROI)"]
    C --> E["Stage 4: License Plate Detection\nYOLOv8 Plate Model"]
    E --> F["Plate Color Classification\nHSV Histogram Analysis"]
    F --> G["OCR Engine\nEasyOCR + CLAHE Enhancement"]
    A --> H["Stage 5: RC Book OCR\nMulti-Pass EasyOCR + Regex NLP"]
    A --> I["Stage 6: 7-Signal Image Forensics\nELA · FFT · Noise · EXIF · Color · Edge · Copy-Move"]
    A --> J["Stage 7: Hybrid RAG Search\nLSRRF Engine (TF-IDF Lexical + Char N-gram Semantic)"]
    A --> K["Stage 8: Tabular ML Fraud Score\nXGBoost + LightGBM Ensemble + SMOTE"]
    D --> L["Multi-Source Adjudication Engine\nDiscrepancy Detection + Trust Score"]
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M["Final Output\nVerdict · Trust Score · Report · Annotated Image"]
```

---

## 4. Agent Workflows

---

### 4.1 Agent 1 — Background Removal Agent

**Role:** Isolate the vehicle from the scene before detection to eliminate false positives from
background clutter.

**Input:** Raw PIL Image (any format — converted to RGB)
**Output:** `(bg_removed_PIL, mask_np, success_flag)` — Clean white-background vehicle image
**Models Used:** rembg U2Net (primary), OpenCV GrabCut (fallback)

**Workflow:**

```
Input: PIL Image (RGB)
         │
         ▼
  ┌──────────────────┐
  │ rembg (U2Net)    │──── available? ─────► U2Net AI Segmentation
  │ available?       │                              │
  └──────────────────┘                              ▼
         │ No                              Composite on white BG
         ▼                                RGBA → RGB + alpha mask
  OpenCV GrabCut
  Center rect: 5%–90% of image
         │
         ▼
  Bitwise AND with mask
  White fill for background pixels
         │
         ▼
  Output: (bg_removed_PIL, mask_np, success_flag)
```

**Mermaid Flowchart:**

```mermaid
flowchart LR
    A["Input: PIL Image (RGB)"] --> B{"rembg\n(U2Net) available?"}
    B -- Yes --> C["U2Net Inference\nAI Segmentation Mask"]
    B -- No --> D["OpenCV GrabCut\nCenter-biased rect (5-90% crop)"]
    C --> E["Composite on White Background\nRGBA to RGB"]
    D --> F["Bitwise mask apply\nWhite fill for background"]
    E --> G["Output: bg_removed_PIL + mask_np + success_flag"]
    F --> G
```

---

### 4.2 Agent 2 — Dual-Model Vehicle Detection Agent

**Role:** Identify the vehicle type in the image with Indian sub-type knowledge, cross-validated
by a general COCO model.

**Input:** BG-removed numpy array
**Output:** List of vehicles with class, conf, box, area, source

**Workflow:**

```
Input: bg_removed_np
         │
    ┌────┴────┐
    │         │
    ▼         ▼
Custom      COCO
YOLOv8s    YOLOv8n
Indian      General
conf=0.15  conf=0.15
    │         │
    └────┬────┘
         ▼
  ADJUDICATION:
  If custom = heavy ONLY (bus/truck)
  AND COCO = car/bike/auto
     → Override: use COCO (custom is wrong)
  Else if custom = empty
     → Use COCO as fallback
  Else
     → Merge (custom priority + COCO supplement)
         │
         ▼
  Sort by vehicle priority, then area desc
         │
         ▼
  Output: [{ class, conf, box, area, source }]
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["Input: BG-Removed np.array"] --> B["Custom YOLOv8s\nIndian Vehicle Model\nconf=0.15"]
    A --> C["COCO YOLOv8n\nGeneral Pretrained\nconf=0.15"]
    B --> D{"Custom says\nheavy vehicle?"}
    C --> D
    D -- "Yes + COCO says car" --> E["COCO Override\nTrust COCO result"]
    D -- "Custom reliable" --> F["Merge Results\nCustom priority + COCO supplement"]
    D -- "Custom empty" --> G["COCO Fallback"]
    E --> H["Sort by vehicle priority\n(car>bike>auto>bus>truck)\nThen by area desc"]
    F --> H
    G --> H
    H --> I["Output: List of vehicles\nclass, conf, box, area, source"]
```

**Vehicle Priority Hierarchy:**

| Priority | Class         | Description         |
|----------|---------------|---------------------|
| 0        | car           | Passenger car       |
| 1        | two_wheelers  | Motorcycle/Scooter  |
| 2        | auto          | Auto-rickshaw       |
| 3        | bicycle       | Bicycle             |
| 4        | tempo         | Tempo/Minivan       |
| 5        | bus           | Bus                 |
| 6        | vehicle_truck | Truck               |
| 7        | truck_tanker  | Tanker              |
| 8        | tractor       | Tractor             |
| 9        | concrete_mixer| Concrete Mixer      |

**Key Innovation — Adjudication Logic:**
If custom model detects ONLY heavy vehicles (bus/truck) AND the COCO model simultaneously
detects car/two-wheeler, the custom model is flagged as wrong and COCO result is used instead.

---

### 4.3 Agent 3 — Damage Detection Agent

**Role:** Localize and classify specific damage types on the vehicle within a tightly cropped ROI.

**Input:** BG-removed image + primary_vehicle_box
**Output:** List of damages with class, norm_class, conf, box, crop_box

**Workflow:**

```
Input: bg_removed_np + vehicle_box [x1,y1,x2,y2]
         │
         ▼
  Crop vehicle region with 8% padding:
  pad_x = (x2-x1) * 0.08
  pad_y = (y2-y1) * 0.08
  crop = img[y1-pad_y : y2+pad_y, x1-pad_x : x2+pad_x]
         │
         ▼
  YOLOv8s Damage Model (Dual-pass: BG-removed + Original)
  conf=0.10 (fallback conf=0.06), spatial deduplication
         │
         ▼
  Map boxes back to full image coordinates:
  full_x = crop_x + offset_x
  full_y = crop_y + offset_y
         │
         ▼
  Normalize class names:
  "body dent" → "Dent"
  "body screcth" → "Screcth" (dataset label spelling)
         │
         ▼
  Output: [{ class, norm_class, conf, box, crop_box }]
```

**Mermaid Flowchart:**

```mermaid
flowchart LR
    A["Input: BG-Removed + Original Image\n+ primary_vehicle_box"] --> B["Crop vehicle region\n+ 8% padding on each side"]
    B --> C["YOLOv8s Damage Model\nconf=0.10 (fallback 0.06)"]
    C --> D["Map coordinates\nback to full-image space"]
    D --> E["Normalize class names\n'body dent' to 'Dent'"]
    E --> F["Output per damage:\nclass, norm_class, conf, box, crop_box"]
```

**Severity Classification Logic:**

| Condition                                  | Severity |
|--------------------------------------------|----------|
| No damages detected                        | None     |
| >= 4 damage boxes OR any conf > 0.75       | Severe   |
| >= 2 damage boxes                          | Moderate |
| 1 damage box                               | Minor    |

---

### 4.4 Agent 4 — License Plate Intelligence Agent

**Role:** Detect, color-classify, and OCR-read the vehicle's number plate. Determine ownership category.

**Input:** Original image np.array (full resolution, before background removal)
**Output:** List of plates with color, label, emoji, ocr_text, category, pill_class

**3-Level Fallback Strategy:**

```
Input: Original Image
         │
         ▼
  Level 1: YOLO Plate Model (conf=0.15)
         │
  Plates found? ──Yes──► HSV Color Classification
         │                    + CLAHE EasyOCR
         │ No
         ▼
  Level 2: YOLO Plate Model RETRY (conf=0.08)
         │
  Plates found? ──Yes──► HSV Color Classification
         │                    + CLAHE EasyOCR
         │ No
         ▼
  Level 3: Full-image EasyOCR scan
  Search for Indian plate regex pattern
  [A-Z]{2}[\d]{1,2}[A-Z]{1,3}[\d]{3,4}
         │
         ▼
  Output: [{ box, conf, color, label, emoji,
             pill, category, ocr_text, crop }]
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["Input: Original Image np.array"] --> B["Level 1: YOLO Plate Model\nconf=0.15 on original image"]
    B -- "Plates found" --> C["HSV Color Classification\n+ EasyOCR with CLAHE"]
    B -- "No plates" --> D["Level 2: YOLO Plate Model\nRetry at conf=0.08 (lower threshold)"]
    D -- "Plates found" --> C
    D -- "Still none" --> E["Level 3: Full-image EasyOCR scan\nLook for Indian plate regex pattern"]
    E --> C
    C --> F["Output: color, label, emoji, ocr_text, category, pill_class"]
```

**Indian Plate Color → Category Mapping (HSV Analysis):**

| Color  | Label                | HSV Range               | Category   |
|--------|----------------------|-------------------------|------------|
| Yellow | Commercial / Taxi    | H:15-45, S>70, V>70     | commercial |
| White  | Private / Personal   | S<50, V>170             | private    |
| Green  | Electric Vehicle     | H:45-90, S>60, V>50     | electric   |
| Black  | Diplomatic / Rental  | V<60                    | diplomatic |
| Blue   | Foreign Diplomatic   | H:100-130, S>60         | diplomatic |
| Red    | Temporary / Govt     | H<10 or H>160, S>80     | temporary  |

**Plate Number Regex (Indian Standard):**

    [A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{3,4}
    Example: GJ 01 RS 8174  →  GJ01RS8174

**OCR Pipeline:**
1. Crop plate region from image
2. Upscale: `scale = max(1, int(60 / plate_height) + 1)`
3. Apply CLAHE: `clipLimit=3.0, tileGridSize=(4,4)`
4. EasyOCR with allowlist: `"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -"`
5. Clean whitespace, validate against Indian plate regex

---

### 4.5 Agent 5 — RC Book OCR Agent

**Role:** Extract structured fields from the Registration Certificate document using multi-pass OCR.

**Input:** RC Book image (PIL / file path / file object)
**Output:** doc_data dict with 7 structured fields

**Workflow:**

```
Input: RC Book image
         │
         ▼
  Resolution check:
  < 800px → upscale to 1600px (CUBIC)
  > 3000px → downscale to 2400px (AREA)
         │
         ▼
  3-Pass OCR Pipeline:
  ┌─────────────────────────────────────┐
  │ Pass 1: Original color image        │
  │ Pass 2: Grayscale + CLAHE           │
  │         clipLimit=2.5, tile=(8,8)   │
  │ Pass 3: Otsu Binarization           │
  │         High-contrast B&W           │
  └─────────────────────────────────────┘
         │
         ▼
  Merge & Deduplicate OCR outputs
  (preserve order, remove duplicates)
         │
         ▼
  Regex Field Extraction:
  1. Registration Number
  2. Vehicle Make/Model
  3. Date of Registration (DD/MM/YYYY)
  4. Expiry Date
  5. Engine Number
  6. Chassis / VIN
  7. Document Type + Owner Name
         │
         ▼
  Output: doc_data dict (7 fields)
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["Input: RC Book image\n(PIL / file / path)"] --> B{"Image resolution\ncheck"}
    B -- "<800px" --> C["Upscale to 1600px\nInterpolation: CUBIC"]
    B -- ">3000px" --> D["Downscale to 2400px\nInterpolation: AREA"]
    B -- "OK" --> E["3-Pass OCR Pipeline"]
    C --> E
    D --> E
    E --> F["Pass 1: Original color image"]
    E --> G["Pass 2: Grayscale + CLAHE\nclipLimit=2.5, tileGrid=(8,8)"]
    E --> H["Pass 3: Otsu Binarization\nHigh-contrast B&W"]
    F --> I["Merge & Deduplicate OCR outputs"]
    G --> I
    H --> I
    I --> J["Regex Field Extraction\n1. Registration Number\n2. Vehicle Make/Model\n3. Dates (DD/MM/YYYY)\n4. Engine Number\n5. Chassis/VIN\n6. Owner Name\n7. Document Type"]
    J --> K["Output: doc_data dict\n7 structured fields"]
```

**Extracted Fields and Regex Patterns:**

| Field               | Pattern / Method                               |
|---------------------|------------------------------------------------|
| Registration Number | `([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{3,4})`    |
| Vehicle Make/Model  | Keyword matching from 21 known Indian makes    |
| Date of Registration| `\d{2}[/\-]\d{2}[/\-]\d{4}`                   |
| Expiry Date         | Second date occurrence in document             |
| Engine Number       | `ENGINE.*?([A-Z0-9]{6,17})`                    |
| Chassis / VIN       | `CHASSIS.*?([A-Z0-9]{10,20})`                  |
| Owner Name          | `OWNER NAME.*?([A-Z\s]{3,29})`                 |

---

### 4.6 Agent 6 — 7-Signal Image Forensics Agent

**Role:** Detect whether the submitted image is AI-generated, stock photo, edited, or digitally
manipulated through a 7-signal ensemble analysis.

**Input:** PIL Image (damage photo)
**Output:** verdict, final_score, confidence, per-signal scores, risk_factors, visualization images

**Signal Architecture:**

```
Input: PIL Image
         │
    ┌────┴──────────────────────────────────┐
    │ 7 Independent Signals (run in parallel)│
    │                                        │
    │ S1: ELA   (Error Level Analysis) w=0.20│
    │ S2: FFT   (Spectral Analysis)    w=0.20│
    │ S3: Noise (PRNU Residual)        w=0.15│
    │ S4: EXIF  (Metadata Audit)       w=0.15│
    │ S5: Color (Kurtosis/Skewness)    w=0.10│
    │ S6: Edge  (Laplacian Uniformity) w=0.10│
    │ S7: Copy  (DCT Block Hash)       w=0.10│
    └────────────────────────────────────────┘
         │
         ▼
  final_score = S1*0.20 + S2*0.20 + S3*0.15
              + S4*0.15 + S5*0.10 + S6*0.10 + S7*0.10
         │
         ▼
  Verdict:
  score < 0.30  → AUTHENTIC
  0.30–0.55     → SUSPICIOUS
  score >= 0.55 → FRAUDULENT
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["Input: PIL Image"] --> S1["Signal 1: ELA\nError Level Analysis\nWeight: 0.20"]
    A --> S2["Signal 2: FFT\nFrequency Spectral Analysis\nWeight: 0.20"]
    A --> S3["Signal 3: Noise\nSensor PRNU Residual\nWeight: 0.15"]
    A --> S4["Signal 4: EXIF\nMetadata Audit\nWeight: 0.15"]
    A --> S5["Signal 5: Color\nKurtosis / Skewness\nWeight: 0.10"]
    A --> S6["Signal 6: Edge\nLaplacian Uniformity\nWeight: 0.10"]
    A --> S7["Signal 7: Copy-Move\nBlock Hash DCT Matching\nWeight: 0.10"]
    S1 --> E["Weighted Ensemble Score\nfinal_score = sum(weight_i x score_i)"]
    S2 --> E
    S3 --> E
    S4 --> E
    S5 --> E
    S6 --> E
    S7 --> E
    E --> V{"Verdict Threshold"}
    V -- "score < 0.30" --> R1["AUTHENTIC"]
    V -- "0.30 <= score < 0.55" --> R2["SUSPICIOUS"]
    V -- "score >= 0.55" --> R3["FRAUDULENT"]
```

---

#### Signal 1 — ELA (Error Level Analysis)

Re-compress JPEG at quality=92 and compute pixel-level difference.
High ELA in patches → splicing/editing. Uniformly high → over-compressed stock image.

```
score_ELA = min(1.0,  (mean_ELA / 25.0) * 0.5
                    + (high_patch * 2.0) * 0.5 )

where:
  mean_ELA   = mean of pixel-level difference after recompression
  high_patch = fraction of pixels where ELA > max(mean_ELA*3, 15)
```

**Mathematical Notation:**

    score_ELA = min(1.0,  μ_ELA/25.0 × 0.5  +  high_patch × 2.0 × 0.5)

Natural photos: score ~0.10–0.25
Edited/AI images: score often > 0.40

---

#### Signal 2 — FFT Spectral Analysis

GAN-generated images leave periodic spectral peaks in the frequency domain.
Real photos follow smooth 1/f spectral decay.

```
2D FFT: fshift = fftshift(fft2(gray_image))
magnitude = log(1 + |fshift|), normalized 0-1

Radial power spectrum computed.
Peak count = number of spikes > 2*std in radial profile.

energy_ratio = center_energy / corner_energy

score_peaks  = min(1.0, peak_count / 20.0)
score_energy = min(1.0, max(0.0, (energy_ratio - 5.0) / 15.0))
score_FFT    = score_peaks * 0.6  +  score_energy * 0.4
```

---

#### Signal 3 — Noise Residual Analysis

Real camera images have sensor noise (PRNU). AI images are unnaturally smooth.

```
High-pass filter:
  noise = image - GaussianBlur(image, kernel=7, sigma=1.5)

sigma = std(noise)

score_noise =
  min(1.0, (1.5 - sigma) / 1.5)   if sigma < 1.5  [AI/smooth]
  min(1.0, (sigma - 15) / 20)     if sigma > 15   [extreme noise]
  0.05                             otherwise       [natural: sigma in 2-8]
```

Natural DSLR/phone: sigma in [2, 8]
AI-generated: sigma < 1.5

---

#### Signal 4 — EXIF Metadata Audit

Real claim photos have camera model, GPS, and timestamp. Stock/AI images lack them.

| Missing Field               | Penalty |
|-----------------------------|---------|
| No camera model             | +0.25   |
| No original timestamp       | +0.20   |
| No GPS data                 | +0.10   |
| Photoshop/GIMP/AI software  | +0.35   |
| No EXIF at all              | +0.30   |

    score_EXIF = min(1.0, sum of penalties)

---

#### Signal 5 — Color Statistical Moments

Per R, G, B channel:

    skewness = (1/n) * sum( ((x_i - mean) / std)^3 )
    kurtosis = (1/n) * sum( ((x_i - mean) / std)^4 ) - 3  [excess kurtosis]

Suspicion rules:
- kurtosis < -0.5 (platykurtic, AI flat): +0.15 per channel
- |skewness| > 2.5: +0.10 per channel
- Uniform high saturation (std_sat < 20, mean_sat > 150): +0.20
- Impossibly saturated (mean_sat > 200): +0.15

    score_color = min(1.0, total_suspicion)

---

#### Signal 6 — Laplacian Edge Uniformity

Real damage photos have chaotic, irregular edges. AI/stock images have smooth, regular edges.

```
Laplacian(I) = d²I/dx² + d²I/dy²

Image divided into 4×4 grid (16 patches).
patch_vars = variance of Laplacian in each patch

inter_patch_var = variance of patch_vars
(high inter_patch_var = natural, chaotic = real damage)

uniformity_score = min(1.0, 1.0 - inter_patch_var / (mean_patch_var^2) * 0.01)
sharpness = min(1.0, overall_lap_variance / 5000.0)

score_edge = uniformity_score * 0.7 + (1 - sharpness) * 0.3
```

---

#### Signal 7 — Copy-Move Detection (DCT Block Hash)

Fraudsters copy a clean vehicle part and paste over damage.

```
Resize image to 256x256.
Divide into 32x32 blocks with 50% stride overlap.

For each block B:
  DCT_8x8 = DCT of first 8x8 of block
  phash(B) = sign(DCT_8x8 - median(DCT_8x8))  [64-bit hash]

If two blocks have same phash AND distance > 2*block_size:
  → Copy-move match found!

score_copy = min(1.0, match_count / 15.0)
```

---

#### Weighted Ensemble Final Score

    final_score = 0.20*S_ela + 0.20*S_fft + 0.15*S_noise
                + 0.15*S_exif + 0.10*S_color + 0.10*S_edge + 0.10*S_copy

    Verdict thresholds:
      T_authentic  = 0.30
      T_suspicious = 0.55

    Confidence formulas:
      AUTHENTIC:  confidence = (1 - final_score/0.30) * 100
      SUSPICIOUS: confidence = ((final_score - 0.30) / (0.55 - 0.30)) * 100
      FRAUDULENT: confidence = ((final_score - 0.55) / (1.0 - 0.55)) * 100

---

### 4.7 Agent 7 — Hybrid RAG Knowledge Retrieval Agent (LSRRF)

**Role:** Retrieve relevant vehicle specifications and insurance policy knowledge to contextualize
the claim using a Lexical-Semantic Reciprocal Rank Fusion algorithm.

**Input:** Claim query string
**Output:** Top-K diverse documents with scores

**LSRRF Algorithm:**

```
Query
  │
  ├── Lexical Component:
  │   TF-IDF word n-grams (1,2)
  │   max_features=10,000, sublinear_tf=True
  │   Cosine similarity → rank_lex(d) for each doc d
  │
  └── Semantic Component:
      TF-IDF char_wb n-grams (3,4)
      max_features=10,000, sublinear_tf=True
      Cosine similarity → rank_sem(d) for each doc d
         │
         ▼
  LSRRF Fusion:
  score(d) = alpha * 1/(k + rank_lex(d) + 1)
           + (1-alpha) * 1/(k + rank_sem(d) + 1)
           + beta * (sim_lex(d) + sim_sem(d)) / 2

  alpha = 0.5  [lexical/semantic balance]
  beta  = 0.2  [raw cosine boost]
  k     = 60   [RRF smoothing constant]
         │
         ▼
  Normalize scores min-max → [0, 1]
         │
         ▼
  MMR Re-ranking:
  MMR(d_i) = lambda * relevance(d_i, q)
           - (1 - lambda) * max_sim(d_i, already_selected)
  lambda = 0.65
         │
         ▼
  Filter: score < 1e-4 removed (noise threshold)
         │
         ▼
  Output: Top-K diverse documents
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["Query: claim object + context"] --> B["Lexical Component\nTF-IDF word n-grams (1,2)\nmax_features=10,000\nsublinear_tf=True"]
    A --> C["Semantic Component\nTF-IDF char_wb n-grams (3,4)\nmax_features=10,000\nsublinear_tf=True"]
    B --> D["Cosine Similarity -> Rank lexically"]
    C --> E["Cosine Similarity -> Rank semantically"]
    D --> F["LSRRF Fusion Score"]
    E --> F
    F --> G["Normalize scores min-max 0 to 1"]
    G --> H["MMR Re-ranking\nBalance relevance vs diversity\nlambda=0.65"]
    H --> I["Filter by confidence threshold 1e-4"]
    I --> J["Top-K diverse results"]
```

**LSRRF Fusion Formula:**

    score_LSRRF(d) = alpha * 1/(k + r_lex(d) + 1)
                   + (1 - alpha) * 1/(k + r_sem(d) + 1)
                   + beta * (sim_lex(d) + sim_sem(d)) / 2

**MMR Re-ranking Formula:**

    MMR(d_i) = lambda * relevance(d_i, q)
             - (1 - lambda) * max_{d_j in S} sim(d_i, d_j)

    where S = set of already-selected documents, lambda = 0.65

**Anti-Overfitting Measures:**

| Measure                    | Mechanism                                  | Analog in Neural Net     |
|----------------------------|--------------------------------------------|--------------------------|
| max_features=10,000        | Prune rare/noisy vocabulary                | L1 regularization        |
| sublinear_tf=True          | log(tf+1) dampens frequency dominance      | L2 regularization        |
| min_df=2 (lexical), 3 (sem)| Remove hapax legomena (single-occurrence)  | Noise removal            |
| Stratified sampling        | Cap 600 docs per source                    | Balanced mini-batch      |
| MMR re-ranking             | Eliminate near-duplicate results           | Dropout equivalent       |
| Score normalization        | 0-1 range, meaningful confidence           | Feature scaling          |
| Confidence threshold 1e-4  | Filter noise retrievals                    | Threshold pruning        |

---

### 4.8 Agent 8 — Tabular ML Fraud Risk Agent

**Role:** Score the insurance claim against historical fraud patterns using structured claim metadata.

**Input:** Claim metadata features (structured from fraud_oracle.csv format)
**Output:** ml_fraud_prob (float 0-1)

**Training Workflow:**

```
fraud_oracle.csv (15,420 rows x 33 features: 14,497 legit / 923 fraud = 5.99%)
         │
         ▼
  Drop leakage columns:
  PolicyNumber, RepNumber
  (unique identifiers — model would memorize them)
         │
         ▼
  Stratified 80/20 Train-Test Split FIRST (seed=42)
  Train = 12,336 (11,598 legit / 738 fraud)
  Test  =  3,084 ( 2,899 legit / 185 fraud) [100% isolated]
         │
         ▼
  Feature Engineering (44 features total, encoders fit on TRAIN only):
  ├── 13 Ordinal Encodings (VehiclePrice, Days, Age, etc.)
  ├──  6 Binary Flags (PoliceReport, Witness, Fault, Sex, etc.)
  ├──  7 Interaction Features (Price_ClaimSpeed, Age_Supplements, etc.)
  ├──  1 Manual Risk Score (composite of 9 risk indicators)
  └──  9 Categorical Encodings (fit on Train only, unseen → -1)
         │
         ▼
  SMOTE Oversampling (on TRAIN only):
  sampling_strategy=0.5, k_neighbors=5
  Before: 0=11,598  1=738   (15.7:1 ratio)
  After:  0=11,598  1=5,799 (2.0:1 ratio, +5,061 synthetic)
         │
         ▼
  RobustScaler (fit on TRAIN only — zero test leakage)
         │
         ├── XGBoost:
         │   n_estimators=500, lr=0.03, max_depth=5
         │   scale_pos_weight=2.0, eval_metric="aucpr"
         │
         └── LightGBM:
             n_estimators=600, lr=0.02, num_leaves=31
             scale_pos_weight=2.0
         │
         ▼
  Soft-Voting Ensemble:
  prob = (XGB_prob + LGBM_prob) / 2
         │
         ▼
  Classification Threshold = 0.35
  Test Results: ROC-AUC=0.8417 | PR-AUC=0.2462 | Prec=0.2215 | Rec=0.3892 | F1=0.2824 | MCC=0.2335
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["fraud_oracle.csv\n15,420 rows x 33 features"] --> B["Drop leakage cols\nPolicyNumber, RepNumber"]
    B --> C["Feature Engineering\n13 ordinal encodings\n6 binary flags\n7 interaction features\n1 manual risk score"]
    C --> D["Stratified 80/20 train-test split\nseed=42"]
    D --> E["SMOTE Oversampling\nsampling_strategy=0.5\nk_neighbors=5"]
    E --> F["RobustScaler\nFit on train only"]
    F --> G1["XGBoost\nn_est=600, lr=0.03, depth=6\nscale_pos_weight=15.7"]
    F --> G2["LightGBM\nn_est=800, lr=0.02, leaves=63\nis_unbalance=True"]
    G1 --> H["Soft-Voting Ensemble\nprob = (XGB_prob + LGBM_prob) / 2"]
    G2 --> H
    H --> I["Threshold=0.35 -> Fraud / Legit label"]
```

**Engineered Feature Interactions:**

| Feature Name       | Formula                                           | Fraud Rationale                          |
|--------------------|---------------------------------------------------|------------------------------------------|
| Price_ClaimSpeed   | VehiclePrice_ord x (5 - Days_Policy_Claim_ord)    | High-value car claimed very quickly      |
| Age_Supplements    | AgeOfVehicle_ord x Supplements_ord                | Old car with many add-on supplements     |
| Claims_NoPolice    | PastClaims_ord x (1 - PoliceReport_bin)           | Repeat claims without police reports     |
| RecentMove_Flag    | AddressChange_ord <= 1                            | Recently changed address near claim date |
| Policy_Claim_Lag   | Days_Policy_Accident_ord - Days_Policy_Claim_ord  | Abnormal gap between accident and claim  |
| WeekEnd_Claim      | WeekOfMonthClaimed >= 4                           | End-of-month weekend claims are riskier  |
| ManualRiskScore    | sum(PastClaims*2 + Supplements + AddressChange..) | Composite 9-factor risk score            |

**Why Accuracy is NOT Used:**

    Class imbalance = 15.7 : 1 (Legit : Fraud)
    A "predict-all-legitimate" model achieves 94% accuracy with 0% fraud detected.
    This is useless for fraud detection.

    Metrics used:
    - PR-AUC  (primary): Area under Precision-Recall curve
    - ROC-AUC           : Discrimination ability
    - F1-Fraud          : Fraud class F1 score
    - MCC               : Matthews Correlation Coefficient

    PR-AUC = integral from 0 to 1 of Precision(Recall) dRecall

    MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))

---

## 5. Multi-Source Adjudication Engine

The final verdict is computed by cross-validating outputs from all 8 agents:

```
Inputs from All Agents:
  - YOLO: vehicle class detected
  - YOLO: plate OCR text
  - RC Book OCR: registration number, make/model
  - Claim Statement: plate text (regex extracted)
  - Forensics: verdict + score
  - ML: fraud probability score
         │
         ▼
  6 Discrepancy Checks:

  A. No plate detected?
     → FRAUD override (mandatory submission requirement)

  B. Yellow plate + car claim?
     → Commercial/Private category conflict

  C. RC plate number != Statement plate number?
     → Registration document mismatch

  D. YOLO OCR plate != Statement plate?
     → Plate swap / wrong vehicle submitted

  E. YOLO vehicle class != claimed vehicle type?
     → Vehicle category conflict (e.g., bus vs car claim)

  F. RC make != Statement vehicle make?
     → Vehicle model conflict
         │
         ▼
  Trust Score Calculation:
  No plate:        trust = 0  (INVALID SUBMISSION)
  Has discrepancy: trust = max(5, 35 - 12*n_discrepancies - 20*forensic_score)
  No damage found: trust = 65 (UNDER REVIEW)
  All pass:        trust = max(70, 100 - 40*forensic_score - 20*ml_prob)
```

**Mermaid Flowchart:**

```mermaid
flowchart TD
    A["Agent Outputs:\n- YOLO vehicle class\n- YOLO plate OCR text\n- RC Book OCR fields\n- Claim statement plate\n- Forensics verdict\n- ML fraud score"] --> B["Discrepancy Checks"]
    B --> C["Check A: No plate detected?\n-> FRAUD override"]
    B --> D["Check B: Yellow plate + car claim?\n-> Commercial/Private conflict"]
    B --> E["Check C: RC plate != Statement plate?\n-> Registration mismatch"]
    B --> F["Check D: YOLO OCR != Statement plate?\n-> Plate swap / wrong vehicle"]
    B --> G["Check E: YOLO vehicle class != claim type?\n-> Vehicle category conflict"]
    B --> H["Check F: RC make != Statement make?\n-> Vehicle model conflict"]
    C --> I["Trust Score Calculation"]
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J{"Verdict"}
    J -- "No plate" --> K["INVALID SUBMISSION\nTrust Score = 0"]
    J -- "Has discrepancy" --> L["CLAIM CONTRADICTED\nTrust = max(5, 35 - 12*discrepancies - 20*forensic_score)"]
    J -- "No damage found" --> M["UNDER REVIEW\nTrust Score = 65"]
    J -- "All checks pass" --> N["CLAIM VERIFIED\nTrust = max(70, 100 - 40*forensic_score - 20*ML_prob)"]
```

**Trust Score Formulas:**

    TrustScore_supported    = max(70,  100 - 40 * forensic_score - 20 * ml_fraud_prob)
    TrustScore_contradicted = max(5,   35  - 12 * n_discrepancies - 20 * forensic_score)
    TrustScore_review       = 65   (fixed — insufficient evidence)
    TrustScore_no_plate     = 0    (hard override — invalid submission)

---

## 6. Datasets

### 6.1 Computer Vision Training Datasets (Exact Counts on Disk)

| Dataset                       | Purpose                    | Exact Images / Split on Disk                | Val Metrics (Best Epoch)                        |
|-------------------------------|----------------------------|---------------------------------------------|-------------------------------------------------|
| Indian Vehicles Dataset       | Vehicle type detection     | **750** images (620 train / 130 val; 5,491 / 925 boxes) | mAP@50 = **0.2186**, P = 0.606, R = 0.192 (ep 8) |
| Car Damage YOLO Dataset       | Damage localization        | **247** images (235 train incl. aug / 12 val; 408 / 20 boxes) | mAP@50 = **0.2380**, P = 0.311, R = 0.283 (ep 20)|
| Numberplate Dataset           | License plate detection    | **160** images (128 train / 32 val; 208 / 53 boxes) | mAP@50 = **0.0988**, P = 0.251, R = 0.132 (ep 10)|
| IDD-20k-II                    | Supplementary Indian roads | **10,098** images on disk (unused in `app.py`) | —                                               |
| Vehicle Identification Dataset| Vehicle screenshots        | **422** images on disk (unused in `app.py`) | —                                               |
| Honda Car Dataset             | Pricing / variant table    | **0** images (`honda_sell_data.csv`: 4,999 × 25 CSV) | —                                               |

### 6.2 RAG Knowledge Base Datasets

| Dataset                          | Raw Docs | Indexed Docs (Cap 600) | Key Fields                                                        |
|----------------------------------|----------|------------------------|-------------------------------------------------------------------|
| UCI Automobile Imports 1985      | 205      | 205                    | make, engine_size, HP, city_mpg, hwy_mpg, price, risk_symboling   |
| Synthetic Transportation v2      | 500      | 500                    | Road_ID, Vehicle_Type, Avg_Speed, Weather, Road_Condition, Severity|
| Comprehensive Transport (Car)    | 504      | 504                    | name, price, fuel, mileage, engine CC, power, transmission, safety|
| Comprehensive Transport (Bike)   | 561      | 561                    | name, price, fuel, mileage, engine CC, power, transmission, safety|
| Indian Car Dataset (shrey_car)   | 1,276    | 600 (stride capped)    | Make, Model, Variant, Ex-Showroom Price, Fuel Type, Displacement  |

**Total RAG Documents:** `3,046` raw documents → **`2,370` indexed documents** (`hybrid_rag_index.pkl`: lexical matrix `(2370, 6182)`, semantic matrix `(2370, 10000)`). On the 4 built-in evaluation queries in `hybrid_rag_engine.py`, `MRR = 0.8750` and `P@3 = 0.6667`.

### 6.3 Insurance Fraud ML Dataset

**Dataset:** `fraud_oracle.csv`

| Property                  | Verified Value                                    |
|---------------------------|---------------------------------------------------|
| Total records             | **15,420** rows (14,497 legit / 923 fraud)        |
| Features (raw)            | 33 columns (PolicyNumber, RepNumber dropped)      |
| Target variable           | FraudFound_P (binary: 0 = legit, 1 = fraud)       |
| Class ratio               | **15.7 : 1** (Fraud prevalence: **5.99%**)        |
| Stratified 80/20 split    | Train = **12,336** (738 fraud) / Test = **3,084** (185 fraud, 2,899 legit) |
| After feature engineering | **44** features (`feature_names.json`)            |
| After SMOTE (train only)  | **11,598** legit / **5,799** fraud (2:1, +5,061 synthetic) |

**Key Raw Features:**
- VehiclePrice, AgeOfVehicle, AgeOfPolicyHolder
- Days_Policy_Accident, Days_Policy_Claim
- PastNumberOfClaims, NumberOfSuppliments
- PoliceReportFiled, WitnessPresent, Fault
- AddressChange_Claim, AgentType, NumberOfCars
- Make, AccidentArea, PolicyType, BasePolicy

---

## 7. Input Preparation

### 7.1 User Input Channels

The system accepts four channels of input:

```
Channel 1: Vehicle Damage Photo / Live Camera
  Format:    JPEG / PNG upload or st.camera_input() capture
  Processing: PIL.Image.open() → convert("RGB") → np.array
  Used by:   Vehicle detection, Damage detection, Plate detection, Forensics

Channel 2: RC Book / Registration Document
  Format:    JPEG / PNG
  Processing: PIL.Image.open() → resolution adjustment → 3-pass OCR → regex
  Used by:   Document OCR Agent

Channel 3: Claim Statement (Free Text)
  Format:    Plain text string
  Processing: upper() → regex plate extraction → RAG query construction
  Used by:   Adjudication Engine, RAG Agent

Channel 4: Claim Configuration & Policy History (Sidebar)
  Fields:    Policy ID, Vehicle Category, Mode + Optional Policy History (ML inputs)
  Used by:   Adjudication engine & Tabular ML Ensemble
```

### 7.2 Image Preprocessing Pipeline

```
Step 1: Load
  → PIL.Image.open(file)
  → img.convert("RGB")

Step 2: Background Removal
  → bg_removed_PIL, mask_np = remove_background(img_rgb)
  → Creates clean white-background vehicle image

Step 3: Convert for YOLO
  → bg_removed_np = np.array(bg_removed_PIL)
  → dtype: uint8, shape: (H, W, 3)

Step 4: Vehicle Crop for Damage (Dual-Pass)
  → vehicle_box = [x1, y1, x2, y2]
  → pad_x = (x2-x1) * 0.08
  → crop = img[y1-pad_y : y2+pad_y, x1-pad_x : x2+pad_x]

Step 5: Plate Crop Preparation
  → plate_crop = img[y1-2:y2+2, x1-2:x2+2]  (2px safety margin)
  → scale = max(1, int(60 / plate_height) + 1)
  → big = cv2.resize(crop, (pw*scale, ph*scale), INTER_CUBIC)
  → gray = cv2.cvtColor(big, COLOR_RGB2GRAY)
  → clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4))
  → enhanced = clahe.apply(gray)

Step 6: RC Book Preparation
  → If max(H,W) < 800: upscale to 1600px (INTER_CUBIC)
  → If max(H,W) > 3000: downscale to 2400px (INTER_AREA)
```

### 7.3 Text Preprocessing Pipeline

```
Step 1: Plate extraction from claim statement
  → text.upper()
  → regex: [A-Z]{2}[0-9\s\-]{1,3}[A-Z\s\-]{1,3}[0-9]{3,4}
  → stmt_plate = match.group(0).replace(" ","").replace("-","")

Step 2: RC Book OCR text cleaning
  → strip accents (unicode normalization)
  → remove \s\-\. to create clean token stream
  → OCR error correction for state code positions:
    e.g., "GJO" → "GJ0" (O→0 after 2-letter state codes)

Step 3: RAG query construction
  → q = f"{vehicle_class} accident damage bumper hood
           insurance policy repair cost coverage"
  → Used for LSRRF hybrid retrieval
```

---

## 8. System Output

### 8.1 Final Adjudication Output Dictionary

```python
{
  # Verdict
  "claim_status":        "supported" | "contradicted" | "not_enough_information",
  "verdict_title":       str,           # Human-readable verdict
  "trust_score":         int (0-100),   # Claim trustworthiness score
  "has_discrepancy":     bool,
  "discrepancies":       [str, ...],    # List of all detected conflicts
  "primary_damage":      str,           # Top damage class name
  "severity":            "None" | "Minor" | "Moderate" | "Severe",

  # Plate Intelligence
  "statement_plate":     str,           # Plate extracted from claim text
  "detected_plate_str":  str,           # Plate from YOLO + EasyOCR
  "plate_categories":    [str, ...],    # Color categories of detected plates
  "no_plate_fraud":      bool,          # True = mandatory fraud flag

  # Visual Outputs
  "annotated_image":     PIL.Image,     # All bounding boxes drawn
  "bg_removed_image":    PIL.Image,     # Background-removed view
  "bg_removal_success":  bool,

  # Forensics (7-Signal)
  "forensics": {
    "verdict":      "AUTHENTIC" | "SUSPICIOUS" | "FRAUDULENT",
    "final_score":  float,              # 0 = clean, 1 = certain fraud
    "confidence":   float,              # 0-100%
    "signals": {
      "ela":   { "score": float, "mean_ela": float, "note": str, "ela_image": np.array },
      "fft":   { "score": float, "peak_count": int, "energy_ratio": float, "fft_image": np.array },
      "noise": { "score": float, "noise_std": float, "note": str, "noise_image": np.array },
      "exif":  { "score": float, "has_camera": bool, "has_gps": bool, "flags": [str] },
      "color": { "score": float, "channels": {...}, "sat_mean": float },
      "edge":  { "score": float, "inter_patch_var": float, "note": str },
      "copy":  { "score": float, "match_count": int, "note": str }
    },
    "risk_factors": [str, ...],
    "ela_image":    np.array,           # Visualization for display
    "fft_image":    np.array,
    "noise_image":  np.array
  },

  # RAG Results
  "rag_matches": [
    {
      "lsrrf_score":  float,
      "norm_score":   float,            # Normalized 0-1
      "lexical_sim":  float,
      "semantic_sim": float,
      "source":       str,              # Dataset name
      "text":         str,              # Retrieved document text
      "metadata":     dict,
      "mmr_reranked": bool
    }, ...
  ],

  # ML Fraud
  "ml_fraud_prob":  float,              # XGBoost+LightGBM ensemble probability

  # Document OCR
  "doc_data": {
    "document_type":       str,         # "Certificate of Registration (Form 23A)"
    "full_name":           str,
    "registration_number": str,
    "expiry_date":         str,
    "date_of_reg":         str,
    "vehicle_make_model":  str,
    "engine_number":       str,
    "chassis_number":      str,
    "vehicle_class":       str,
    "rc_condition":        str,
    "hologram_security":   str,
    "raw_text":            str          # Full OCR text dump
  },

  # Detection Lists
  "vehicles": [{ "class": str, "conf": float, "box": [x1,y1,x2,y2],
                 "area": int, "source": "custom"|"coco" }, ...],
  "damages":  [{ "class": str, "norm_class": str, "conf": float,
                 "box": [x1,y1,x2,y2], "crop_box": [x1,y1,x2,y2] }, ...],
  "plates":   [{ "box": list, "conf": float, "color": str, "label": str,
                 "emoji": str, "pill": str, "category": str,
                 "ocr_text": str, "crop": PIL.Image }, ...]
}
```

### 8.2 UI Output Tabs (Streamlit Dashboard — 6 Tabs)

| Tab | Title | Content |
|---|---|---|
| Tab 1 | 📋 Adjudication Summary | Trust score tile, verdict banner, ML ensemble risk, verification cross-check & annotated image |
| Tab 2 | 🎯 YOLO Damage Detections | Stage 1 BG-removed image, Stage 2 vehicle boxes, Stage 3 dual-pass damage crop detections |
| Tab 3 | 🚘 Number Plate Intelligence | Plate crops, HSV color category pills, OCR text, and 3-way plate consistency |
| Tab 4 | 🛡️ 7-Signal Image Forensics | ELA heatmap and scores/notes for all 7 forensic signals |
| Tab 5 | ⚡ LSRRF Hybrid RAG Search | Retrieved vehicle knowledge with source tags and normalized LSRRF + MMR scores |
| Tab 6 | 📄 Document OCR & Compliance | Extracted RC Book fields table and separate plate/model compliance status pills |

---

## 9. Graphs and Visualizations

### 9.1 ML Diagnostics (Generated by insurance_fraud_ml.py)

**File: ml_outputs/fraud_diagnostics.png** — 18x11 inch, 2x3 panel figure

| Panel   | Title                     | Content                                               |
|---------|---------------------------|-------------------------------------------------------|
| (0,0)   | ROC Curves                | XGBoost + LightGBM + Ensemble curves with AUC values  |
| (0,1)   | Precision-Recall Curves   | Key metric for imbalanced data; random baseline shown |
| (0,2)   | Metric Comparison Bar     | ROC-AUC, PR-AUC, F1-Fraud, MCC side-by-side           |
| (1,0)   | Confusion Matrix Heatmap  | Best model (PR-AUC): TN FP FN TP in blue colormap     |
| (1,1)   | Top-15 Feature Importance | Horizontal bar chart for best model                   |
| (1,2)   | Score Distribution        | Fraud vs Legit probability density overlap            |

**File: ml_outputs/imbalance_problem.png** — Class imbalance illustration

- Left: Class count bar — Legit(14,497) vs Fraud(923) showing 15.7:1 ratio (5.99% fraud)
- Right: Accuracy vs F1-Fraud comparison: All-Legitimate baseline (94.0% acc, 0.0% F1) vs SMOTE+Ensemble (88.1% acc, 28.2% F1)

### 9.2 Forensics Visualization Outputs (per claim submission)

| Image       | Content                          | Computation                                      |
|-------------|----------------------------------|--------------------------------------------------|
| ELA Image   | Pixel recompression error x10    | |original - recompressed| * 10, clipped to 255   |
| FFT Image   | Frequency domain (JET colormap)  | magnitude = log(1 + |FFT2D(gray)|), normalized   |
| Noise Image | Sensor noise residual (VIRIDIS)  | noise = image - GaussianBlur(image), amplified x5|

### 9.3 Key Mathematical Formulas for Graphs

**ROC-AUC:**

    ROC-AUC = integral from 0 to 1 of TPR(FPR) d(FPR)
            = P(predicted_fraud_score > predicted_legit_score)

    TPR = TP / (TP + FN)   [Sensitivity / Recall]
    FPR = FP / (FP + TN)   [Fall-out]

**Precision-Recall:**

    Precision = TP / (TP + FP)
    Recall    = TP / (TP + FN)
    F1        = 2 * Precision * Recall / (Precision + Recall)

**Matthews Correlation Coefficient:**

    MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    Range: -1 to +1, where +1 = perfect, 0 = random, -1 = inverse

---

## 10. Pros of the System

| # | Advantage                      | Detail                                                                      |
|---|--------------------------------|-----------------------------------------------------------------------------|
| 1 | Multi-Modal Fusion             | 5 independent evidence channels cross-validated — no single point of failure|
| 2 | Indian-domain specificity      | Custom YOLO for Indian vehicles, Indian plate formats, Indian RC Book OCR   |
| 3 | 3-Level plate fallback         | Plates always extracted — YOLO(0.15) → YOLO(0.08) → full-image OCR scan    |
| 4 | 7-Signal forensics             | Catches AI-generated, GAN, Photoshop, stock, and copy-move fraud images     |
| 5 | Dual-model COCO validation     | Prevents car→bus misclassification (real production bug — resolved)         |
| 6 | SMOTE + Robust metrics         | Handles 15.7:1 class imbalance without accuracy deception                   |
| 7 | LSRRF Hybrid RAG               | Better than pure vector or pure lexical RAG — handles both term types        |
| 8 | MMR diversity                  | No redundant RAG results — diversity equivalent of dropout                   |
| 9 | Anti-leakage ML design         | PolicyNumber/RepNumber dropped, SMOTE+Scaler fit on train only              |
| 10| Real-time Streamlit UI         | Visual inspection of every detection stage in 6 tabs + Live Camera          |
| 11| Background removal             | Eliminates false positives from background objects                          |
| 12| Confidence scores              | Position-in-band confidence & risk metrics per stage                        |

---

## 11. Cons / Limitations

| #  | Limitation                         | Impact                                                             |
|----|------------------------------------|--------------------------------------------------------------------|
| 1  | OCR accuracy on degraded RC books  | Old, crumpled, or poorly scanned documents → partial extractions   |
| 2  | Single-plate assumption            | Multi-plate scenes (two vehicles) confuse cross-validation         |
| 3  | Low-light image quality            | YOLO confidence drops significantly in dark/blurry images          |
| 4  | RAG knowledge gap                  | No insurance pricing or claim history in RAG — only vehicle specs  |
| 5  | Tiny YOLO validation splits        | Damage val set has only 12 imgs (20 boxes); plate dataset 160 imgs |
| 6  | No temporal tracking               | No claim history per Policy ID across sessions                     |
| 7  | Copy-move detector at 256px        | Resizing reduces precision for small copy-move patches             |
| 8  | EXIF unreliable on social media    | WhatsApp/social platforms strip EXIF → penalizes legitimate photos |
| 9  | Computation latency                | 8 sequential agents ~10-30 seconds on CPU, no GPU                 |
| 10 | Background removal errors          | GrabCut fallback can incorrectly segment complex backgrounds       |

---

## 12. Problems Identified and Resolved

| Problem                                   | Root Cause                                                    | Resolution Implemented                                                              |
|-------------------------------------------|---------------------------------------------------------------|------------------------------------------------------------------------------------|
| Custom YOLO calling cars "buses"           | Model trained on limited bus data; large SUVs misclassified   | Dual-model COCO cross-validation: if custom=heavy AND COCO=car → use COCO + IoU dedup|
| Plate not found in cluttered backgrounds   | conf=0.15 threshold missed partially occluded plates          | 3-level fallback: 0.15 → 0.08 → full-image EasyOCR scan                            |
| OCR confusing letter O with digit 0        | EasyOCR character confusion (GJO1 instead of GJ01)            | Post-OCR correction: replace O→0 after state code positions using regex            |
| Yellow RC background degrading OCR         | No CLAHE applied; yellow tint made text hard to read          | 3-pass OCR: original + CLAHE-grayscale + Otsu-binarized variants merged            |
| RAG overfitting (one dataset dominating)   | Indian Car / Comprehensive Transport larger than UCI/Synth    | Stratified sampling: max 600 docs per source, stride-based uniform selection        |
| RAG returning duplicate/redundant results  | Simple top-K returns near-identical documents                 | MMR re-ranking (lambda=0.65) forces result diversity                                |
| ML accuracy fooled by class imbalance      | 15.7:1 imbalance → all-zero model achieves 94% accuracy       | Switched metrics to PR-AUC, F1-Fraud, MCC; applied SMOTE                          |
| Target leakage in ML training              | PolicyNumber/RepNumber = unique IDs → model memorized them    | Explicitly dropped before any train/test split                                     |
| Test set contamination in ML              | Encoding, SMOTE and scaling fitted on full dataset            | Split 80/20 first; encoding, SMOTE and RobustScaler fitted strictly on train fold  |
| Background objects causing false damages   | Damage YOLO ran on full image; road features detected         | Dual-pass damage model (conf=0.10/0.06) runs inside 8%-padded vehicle crop region  |
| Small plate crops failing OCR              | Low-resolution plates too small for reliable character read   | Dynamic upscaling: scale = max(1, int(60 / h) + 1) before OCR                     |
| EasyOCR re-initialization overhead         | EasyOCR reader recreated on every call (~5 seconds each)      | Thread-safe singleton: initialize once globally, reuse across all calls            |
| GAN image not caught by ELA alone          | AI images may compress cleanly, evading ELA signal            | Added 6 additional signals: FFT peaks, noise smoothness, color kurtosis, etc.      |

---

## 13. Complete System Data Flow (Sequence Diagram)

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant BG as Background Removal
    participant VD as Vehicle Detector
    participant DD as Damage Detector
    participant PD as Plate Detector
    participant OCR as Document OCR
    participant FR as Forensics Engine
    participant RAG as LSRRF RAG
    participant ML as Tabular ML
    participant ADJ as Adjudication Engine

    U->>UI: Upload damage photo + RC book + type claim text
    UI->>BG: damage photo (PIL Image)
    BG-->>VD: bg_removed_np (clean vehicle)
    VD->>VD: Custom YOLO + COCO cross-validation
    VD-->>DD: primary_vehicle_box
    DD->>DD: Run damage YOLO inside vehicle crop only
    VD-->>PD: original image + bg_removed
    PD->>PD: 3-level plate detection
    PD->>PD: HSV color classification + CLAHE OCR
    UI->>OCR: RC book (PIL Image)
    OCR->>OCR: 3-pass OCR then regex field extraction
    UI->>FR: damage photo (PIL Image)
    FR->>FR: 7-signal parallel analysis
    UI->>RAG: claim text + vehicle class
    RAG->>RAG: LSRRF fusion + MMR re-rank
    UI->>ML: claim metadata (extracted features)
    ML->>ML: XGBoost + LightGBM then fraud probability
    VD-->>ADJ: vehicle detections
    DD-->>ADJ: damage detections
    PD-->>ADJ: plate data + OCR text
    OCR-->>ADJ: doc_data (RC fields)
    FR-->>ADJ: forensics verdict + score
    RAG-->>ADJ: retrieved context
    ML-->>ADJ: ml_fraud_prob
    ADJ->>ADJ: 6 discrepancy checks then trust score
    ADJ-->>UI: full results dict
    UI-->>U: 6-tab report with annotated images
```

---

## 14. Model Architecture Summary (Verified Weights & Sizes)

| Component           | Model                     | Training Status                                    | Exact Size / Params     |
|---------------------|---------------------------|----------------------------------------------------|-------------------------|
| Vehicle Detector    | YOLOv8n (`train_run`)     | Fine-tuned on Indian vehicle dataset (750 imgs)    | 3,012,798 params (6.20 MB)|
| Vehicle Validator   | YOLOv8n (COCO pretrained) | Pre-trained, no fine-tuning                        | 3,157,200 params (6.55 MB)|
| Damage Detector     | YOLOv8s (`train_v2`)      | Fine-tuned on car damage dataset (247 imgs)        | 11,138,309 params (22.52 MB)|
| Plate Detector      | YOLOv8n (`train_run`)     | Fine-tuned on Indian number plates (160 imgs)      | 3,011,043 params (6.20 MB)|
| OCR Engine          | EasyOCR (CRAFT + CRNN)    | Pre-trained, thread-safe singleton                 | Pre-trained             |
| Background Removal  | U2Net (rembg)             | Pre-trained, with OpenCV GrabCut fallback          | ~44M params             |
| RAG Retriever       | LSRRF TF-IDF              | Fitted on 2,370 stratified docs (lex 6,182 / sem 10k)| Sparse TF-IDF         |
| Fraud Classifier 1  | XGBoost                   | Trained on `fraud_oracle.csv` (zero-leakage split) | 500 trees (depth 5)     |
| Fraud Classifier 2  | LightGBM                  | Trained on `fraud_oracle.csv` (zero-leakage split) | 600 trees (31 leaves)   |

---

## 15. Evaluation Metrics Summary

### Computer Vision — YOLO Models

| Metric   | Formula                    | Purpose                                  |
|----------|----------------------------|------------------------------------------|
| mAP@50   | Mean Average Precision     | Overall detection quality at IoU=0.5     |
| Precision| TP / (TP + FP)             | How often detections are actually correct|
| Recall   | TP / (TP + FN)             | How many real objects are detected       |
| F1       | 2*P*R / (P+R)              | Harmonic mean of Precision and Recall    |

### Insurance Fraud ML

| Metric    | Formula                                       | Why Used                        |
|-----------|-----------------------------------------------|---------------------------------|
| PR-AUC    | Integral of Precision-Recall curve            | PRIMARY — best for imbalanced   |
| ROC-AUC   | Integral of TPR vs FPR curve                  | Overall discrimination ability  |
| F1-Fraud  | 2*P_fraud*R_fraud / (P_fraud + R_fraud)       | Fraud class performance         |
| MCC       | (TP*TN - FP*FN) / sqrt(...)                   | Balanced, handles imbalance     |

    MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    Range: -1 to +1 (0 = random, 1 = perfect)

### RAG Retrieval Quality

| Metric | Formula                                         | Purpose                          |
|--------|-------------------------------------------------|----------------------------------|
| MRR    | (1/|Q|) * sum(1/rank_q) for q in Q             | How early relevant doc is found  |
| P@3    | (relevant results in top-3) / 3                | Precision at top-3 results       |

---

## 16. Related Work / Technology Citations

| Technology                        | Our Use in Project                          | Citation                       |
|-----------------------------------|---------------------------------------------|--------------------------------|
| YOLOv8                            | Vehicle, damage, plate object detection     | Ultralytics, 2023              |
| ELA (Error Level Analysis)        | JPEG recompression forgery detection        | Neal Krawetz, 2007             |
| GAN Spectral Artifacts (FFT)      | AI-generated image detection                | Frank et al., 2020             |
| PRNU / Noise Residual             | Camera sensor fingerprinting                | Lukas et al., 2006             |
| Copy-Move via DCT / pHash         | Image copy-move forgery detection           | Fridrich et al., 2003          |
| Reciprocal Rank Fusion            | Hybrid retrieval fusion algorithm           | Cormack et al., 2009           |
| MMR (Maximal Marginal Relevance)  | Diversity-aware document re-ranking         | Carbonell & Goldstein, 1998    |
| SMOTE                             | Synthetic minority oversampling             | Chawla et al., 2002            |
| XGBoost                           | Gradient boosted tree classifier            | Chen & Guestrin, 2016          |
| LightGBM                          | Leaf-wise gradient boosted trees            | Ke et al., 2017                |
| U2Net                             | Salient object detection / BG removal       | Qin et al., 2020               |
| EasyOCR (CRAFT + CRNN)            | Scene text detection and recognition        | Baek et al., 2019              |

---

## 17. Project File Structure

```
d:\probleam\
│
├── app.py                      ← Main Streamlit application (all 8 agents + UI)
├── fraud_detection_engine.py   ← 7-Signal forensics engine
├── hybrid_rag_engine.py        ← LSRRF hybrid RAG retriever
├── insurance_fraud_ml.py       ← XGBoost + LightGBM training pipeline
├── prepare_rag_data.py         ← RAG corpus preparation from 4 datasets
├── rag_query_engine.py         ← RAG query interface
│
├── trained_models/
│   ├── indian_vehicles/        ← Custom YOLOv8s weights (best.pt)
│   ├── car_damage_yolo/        ← Custom damage detection weights
│   └── numberplate/            ← Custom plate detection weights
│
├── ml_outputs/
│   ├── xgb_model.pkl           ← Trained XGBoost model
│   ├── scaler.pkl              ← Fitted RobustScaler
│   ├── feature_names.json      ← Feature list for inference
│   ├── fraud_diagnostics.png   ← 6-panel evaluation chart
│   └── imbalance_problem.png   ← Class imbalance illustration
│
├── rag_database/
│   ├── unified_rag_documents.json  ← Merged corpus (all 4 datasets)
│   └── hybrid_rag_index.pkl        ← Fitted LSRRF retriever index
│
├── dataset/                    ← Insurance fraud dataset
├── automobile/                 ← UCI Automobile dataset
├── newtransport/               ← Synthetic Transportation dataset
├── comprehancive-transport-dataset/ ← Comprehensive car+bike data
├── indian-car-dataset/         ← Indian car market dataset
├── car demage/ car demage 2/ cardemage 3/  ← Damage image datasets
├── numberplate/                ← Plate image dataset
└── idd-20k-II/                 ← Indian road scene dataset
```

---

**NOTE:** All values, weights, thresholds, and formulas documented in this file are directly
extracted from the production codebase. They reflect the actual implementation, not approximations.

**For paper writing guidance:**
- Abstract + Introduction → Sections 1, 2
- Methodology → Sections 3, 4, 5 (agent workflows + adjudication)
- Dataset → Section 6
- System Design → Sections 7, 8 (input/output)
- Results + Graphs → Sections 9, 15
- Pros and Cons → Sections 10, 11
- Problem Solving / Contributions → Section 12
- Related Work / Literature Review → Section 16
- Conclusion → Summarize Sections 10, 12

---
*File generated from live codebase analysis of ClaimSight AI project.*
*Location: d:\probleam\RESEARCH_PAPER_CONTENT.md*
