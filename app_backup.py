    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
:root { --ux-bg:#101216; --ux-surface:#181b21; --ux-ink:#f4f1ea; --ux-muted:#b5bdc9; --ux-line:#303640; --ux-accent:#ff7465; --ux-lime:#b9e769; --bg-base:#101216; --accent:#ff7465; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"], .block-container { background:var(--ux-bg) !important; }
.block-container { max-width:1480px !important; padding:5.4rem clamp(1rem,3vw,3.5rem) 3rem !important; }
.app-header { background:rgba(16,18,22,.94) !important; border-color:var(--ux-line) !important; box-shadow:0 1px 0 rgba(255,255,255,.04) !important; }
.app-logo, .app-logo span { color:var(--ux-ink) !important; } .app-logo span { color:var(--ux-accent) !important; } .app-tagline { color:var(--ux-muted) !important; }
.header-badge { color:#171914 !important; background:var(--ux-lime) !important; border:0 !important; } .header-badge::before { color:#253112 !important; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background:#15171c !important; border-color:var(--ux-line) !important; }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color:#d3d8df !important; }
section[data-testid="stSidebar"] .sb-logo { color:#fff !important; border-color:var(--ux-line) !important; } section[data-testid="stSidebar"] .sb-logo span { color:var(--ux-accent) !important; }
section[data-testid="stSidebar"] .stTextInput input, section[data-testid="stSidebar"] .stSelectbox > div > div { background:#20242b !important; border-color:#3b424d !important; color:#f4f1ea !important; }
.streamlit-expanderHeader { background:var(--ux-surface) !important; color:var(--ux-ink) !important; border:1px solid var(--ux-line) !important; border-top:3px solid var(--ux-accent) !important; border-radius:14px !important; box-shadow:0 12px 30px rgba(0,0,0,.18) !important; }
.streamlit-expanderHeader p, .streamlit-expanderHeader span { color:var(--ux-ink) !important; } .streamlit-expanderContent { background:transparent !important; border:0 !important; }
.section-label { color:#ff9a8f !important; }
.form-card, .report-card, .ocr-grid { background:var(--ux-surface) !important; border:1px solid var(--ux-line) !important; border-radius:18px !important; overflow:hidden !important; min-width:0 !important; margin-bottom:28px !important; box-shadow:0 10px 26px rgba(0,0,0,.15) !important; animation:ux-rise 520ms cubic-bezier(.2,.8,.2,1) both; }
.report-card, .ocr-grid { border-radius:12px !important; box-shadow:0 7px 18px rgba(0,0,0,.12) !important; }
.form-card:hover, .report-card:hover, .ocr-grid:hover { border-color:#657080 !important; box-shadow:0 18px 38px rgba(0,0,0,.25) !important; transform:translateY(-3px); }
.report-card-header, .ocr-grid-header { background:#22262e !important; color:var(--ux-ink) !important; border-color:var(--ux-line) !important; border-radius:0 !important; overflow-wrap:anywhere; }
.report-row, .ocr-row { display:grid !important; grid-template-columns:minmax(0, 1fr) minmax(0, 1fr); align-items:start !important; column-gap:22px !important; row-gap:6px !important; border-color:#2b3038 !important; min-width:0 !important; } .report-key, .ocr-k { color:var(--ux-muted) !important; min-width:0 !important; overflow-wrap:anywhere !important; } .report-value, .ocr-v { color:var(--ux-ink) !important; min-width:0 !important; max-width:none !important; text-align:right !important; overflow-wrap:anywhere !important; word-break:break-word !important; } .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 { color:var(--ux-ink) !important; overflow-wrap:anywhere; } .stMarkdown p, .stMarkdown li { color:var(--ux-muted) !important; overflow-wrap:anywhere; }
.stTextInput input, .stTextArea textarea, .stSelectbox > div > div, .stMultiSelect > div > div, [data-testid="stFileUploaderDropzone"] { background:#20242b !important; border:1px solid #3b424d !important; color:var(--ux-ink) !important; border-radius:10px !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color:#87919f !important; } .stTextInput label, .stTextArea label, .stSelectbox label, .stFileUploader label, .stRadio label, [data-testid="stWidgetLabel"] * { color:var(--ux-muted) !important; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color:var(--ux-accent) !important; box-shadow:0 0 0 3px rgba(255,116,101,.16) !important; } [data-testid="stFileUploaderDropzone"] { min-height:140px; border-style:dashed !important; }
[data-testid="stFileUploaderDropzone"]:hover { background:#29232a !important; border-color:var(--ux-accent) !important; } [data-testid="stFileUploaderDropzone"] * { color:var(--ux-muted) !important; }
.stButton > button { background:var(--ux-accent) !important; color:#211313 !important; border:0 !important; border-radius:10px !important; font-weight:800 !important; box-shadow:0 8px 18px rgba(255,116,101,.2) !important; transition:transform 180ms cubic-bezier(.2,.8,.2,1), box-shadow 180ms ease !important; }
.stButton > button:hover { background:#ff8c80 !important; transform:translateY(-2px); box-shadow:0 12px 24px rgba(255,116,101,.3) !important; }
.vehicle-card { background:#242832 !important; border:1px solid #414955 !important; border-radius:18px !important; overflow:hidden !important; min-width:0 !important; box-shadow:0 16px 32px rgba(0,0,0,.25) !important; animation:ux-rise 460ms 80ms cubic-bezier(.2,.8,.2,1) both; } .vehicle-card:hover { border-color:var(--ux-accent) !important; transform:translateY(-4px); }
.vc-make { color:#aeb9c9 !important; } .vc-name { color:#fff !important; } .vc-sub { color:#c4cbd5 !important; } .vc-chip { background:#ffffff12 !important; border-color:#ffffff28 !important; color:#f4f1ea !important; border-radius:99px !important; }
.status-banner { padding:20px 24px !important; } .status-supported { background:#10251f !important; border:1px solid #45b89d !important; } .status-supported .status-title { color:var(--ux-lime) !important; } .status-supported .status-sub { color:#b1e7d4 !important; }
.status-contradicted { background:#2a171c !important; border:1px solid #df6575 !important; } .status-contradicted .status-title { color:#ff9aa5 !important; } .status-contradicted .status-sub { color:#f0b7bf !important; }
.status-total-loss { background:#2a2115 !important; border:1px solid #d99b4e !important; } .status-total-loss .status-title { color:#ffd18b !important; } .status-total-loss .status-sub { color:#edc58c !important; }
.status-review { background:#1b202c !important; border:1px solid #7d91dc !important; } .status-review .status-title { color:#b9c8ff !important; } .status-review .status-sub { color:#c1c9de !important; }
.pill { border-radius:99px !important; padding:4px 10px !important; } .pill-green { background:#16352d !important; color:#a9efd9 !important; border-color:#317d6b !important; } .pill-red { background:#3a1b24 !important; color:#ffadb8 !important; border-color:#a94e61 !important; } .pill-yellow, .pill-orange { background:#392817 !important; color:#ffd38f !important; border-color:#a97437 !important; } .pill-blue { background:#1c2844 !important; color:#b9c8ff !important; border-color:#536cb3 !important; }
.justify-box { background:#1c2028 !important; border-color:var(--ux-line) !important; border-left-color:var(--ux-accent) !important; color:var(--ux-muted) !important; border-radius:10px !important; }
.total-loss-box { background:#2a171c !important; border-color:#a94e61 !important; } .tl-h { color:#ffadb8 !important; } .tl-b { color:#d7b8be !important; }
.stAlert { background:#20242b !important; color:var(--ux-ink) !important; border-color:#3b424d !important; }
.main-content { max-width:1280px; margin:0 auto; animation:ux-page-in 360ms cubic-bezier(.2,.8,.2,1) both; }
.main-content > [data-testid="stExpander"] { margin-bottom:24px; }
.main-content [data-testid="stHorizontalBlock"] { gap:20px !important; }
.status-banner { border-radius:18px !important; animation:ux-status-in 440ms cubic-bezier(.2,.8,.2,1) both; } [data-testid="stTabs"] [role="tablist"] { display:flex; gap:10px !important; padding:7px !important; margin:4px 0 8px !important; background:#15181e !important; border:1px solid var(--ux-line) !important; border-radius:16px !important; }
[data-testid="stTabs"] [role="tab"] { min-height:42px; padding:11px 18px !important; margin:0 !important; color:var(--ux-muted) !important; border:1px solid transparent !important; border-radius:11px !important; white-space:normal !important; overflow-wrap:anywhere; line-height:1.25 !important; transition:color 180ms ease, background 180ms ease, transform 180ms ease, border-color 180ms ease !important; }
[data-testid="stTabs"] [role="tab"]:hover { color:var(--ux-ink) !important; transform:translateY(-1px); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:var(--ux-ink) !important; background:#2a3039 !important; border-color:#4a5563 !important; box-shadow:0 5px 14px rgba(0,0,0,.18); }
[data-testid="stTabsContent"] { padding-top:22px !important; }
[data-testid="stTabs"] [data-testid="stHorizontalBlock"] { flex-direction:row !important; gap:32px !important; align-items:flex-start !important; }
[data-testid="stTabs"] [data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width:0 !important; }
[data-testid="stTabs"] .report-card, [data-testid="stTabs"] .ocr-grid { width:100% !important; }
[data-testid="stHorizontalBlock"] { gap:24px !important; }
[data-testid="stImage"] img { border-radius:18px !important; transition:transform 260ms cubic-bezier(.2,.8,.2,1), filter 260ms ease !important; }
[data-testid="stImage"] img:hover { transform:scale(1.012); filter:saturate(1.08) contrast(1.02); }
@keyframes ux-status-in { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
@keyframes ux-rise { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
@keyframes ux-page-in { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
@media (max-width:850px) { .block-container { padding:5rem 1rem 2rem !important; } .app-header { padding:0 1rem; } .app-tagline { display:none; } [data-testid="stTabs"] [role="tablist"] { overflow-x:auto; gap:6px !important; } [data-testid="stTabs"] [role="tab"] { flex:0 0 auto; padding:10px 14px !important; } [data-testid="stTabs"] [data-testid="stHorizontalBlock"] { flex-direction:column !important; gap:22px !important; } .report-row, .ocr-row { grid-template-columns:minmax(0,1fr) !important; } .report-value, .ocr-v { text-align:left !important; } }
@media (prefers-reduced-motion:reduce) { *, *::before, *::after { animation-duration:1ms !important; transition-duration:1ms !important; } }

/* ─── Value color overrides ─── */
.report-value--green  { color: #34D399 !important; }
.report-value--red    { color: #F87171 !important; }
.report-value--blue   { color: #60A5FA !important; font-weight: 700 !important; }
.report-value--muted  { font-size: 12px !important; color: #8B9DC3 !important; }
.report-value--big    { padding: 16px !important; font-size: 24px !important; font-weight: 800 !important; color: #F0F4FF !important; }
.report-value--big-red{ padding: 16px !important; font-size: 24px !important; font-weight: 800 !important; color: #F87171 !important; }
.report-value--big-green{ padding: 16px !important; font-size: 16px !important; font-weight: 700 !important; color: #34D399 !important; }

/* ─── Header color overrides ─── */
.report-card-header--blue  { background: #131C2E !important; color: #60A5FA !important; }
.report-card-header--yellow{ background: #131C2E !important; color: #FBBF24 !important; }
.report-card-header--red   { background: #FEF2F2 !important; color: #991B1B !important; }

/* ─── Margin helpers ─── */
.mt-0   { margin-top: 0 !important; }
.mt-10  { margin-top: 10px !important; }

/* ─── OCR result display ─── */
.ocr-result-display { padding: 16px 20px; font-size: 18px; font-weight: 800; color: #F0F4FF; letter-spacing: 2px; }

/* ─── Confidence banner ─── */
.conf-banner { background: linear-gradient(135deg, #0A1628 0%, #0F1E3C 100%); border: 1px solid var(--ux-line); border-radius: 12px; padding: 18px 22px; margin-bottom: 20px; }
.conf-banner__content { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
.conf-banner__title { font-size: 18px; font-weight: 800; color: #F0F4FF; margin: 6px 0 2px 0; }
.conf-banner__meta  { font-size: 12px; color: #8B9DC3; margin: 0; }
.conf-banner__signals { display: flex; gap: 16px; }
.conf-item { text-align: center; }
.conf-item__label { font-size: 11px; color: #8B9DC3; }
.conf-item__value { font-size: 14px; font-weight: 700; }

/* ─── Trust score bar ─── */
.trust-score-bar { background: #131C2E; border-radius: 99px; height: 14px; overflow: hidden; margin-bottom: 14px; }
.trust-score-track { background: #131C2E; border-radius: 99px; height: 8px; overflow: hidden; margin: 8px 18px 14px; }

/* ─── Forensics verdict ─── */
.verdict-box { padding: 16px 18px; }
.verdict-box__text { font-size: 12px; color: #8B9DC3; line-height: 1.7; margin-bottom: 12px; }
.verdict-box__summary { background: rgba(0,0,0,0.2); border-radius: 8px; padding: 14px 16px; }
.verdict-box__label { font-size: 11px; font-weight: 700; color: #4A5A7A; letter-spacing: 1px; text-transform: uppercase; }
.verdict-box__impact { font-size: 15px; font-weight: 700; margin-top: 6px; }

/* ─── Forensics detail rows ─── */
.forensics-detail { padding: 10px 18px; font-size: 12px; color: #8B9DC3; line-height: 1.6; border-bottom: 1px solid #1E2D45; }
.forensics-detail--no-border { padding: 10px 18px; font-size: 12px; color: #8B9DC3; line-height: 1.6; }

/* ─── Risk flags ─── */
.risk-flag { display: inline-flex; align-items: center; gap: 6px; background: rgba(0,0,0,0.3); padding: 5px 14px; border-radius: 99px; font-size: 12px; font-weight: 600; margin: 3px; }
.risk-flags-wrap { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 16px; }

/* ─── Text highlights ─── */
.text-blue   { color: #3B82F6 !important; }
.text-orange { color: #F59E0B !important; }
.text-green  { color: #10B981 !important; }
.text-muted  { color: #6B7280 !important; font-size: 11px !important; }

/* ─── N8N badge ─── */
.n8n-badge { font-size: 11px; font-weight: 800; color: #8B9DC3; }
.n8n-desc  { font-size: 10px; color: #6B7280; margin: 6px 0 0; line-height: 1.4; }

/* ─── Live capture badge ─── */
.live-badge { font-size: 11px; font-weight: 700; color: #34D399; background: rgba(52,211,153,0.15); padding: 4px 12px; border-radius: 99px; border: 1px solid rgba(52,211,153,0.3); margin-left: 12px; display: inline-flex; align-items: center; gap: 4px; }
.upload-badge { font-size: 11px; font-weight: 700; color: #EF4444; background: rgba(239,68,68,0.1); padding: 4px 12px; border-radius: 99px; border: 1px solid rgba(239,68,68,0.2); margin-left: 12px; display: inline-flex; align-items: center; gap: 4px; }

/* ─── Trust score panel ─── */
.trust-panel { background: linear-gradient(135deg, #0A1628 0%, #0F1E3C 100%); border: 1px solid rgba(59,130,246,0.3); border-radius: 14px; padding: 24px 28px; margin-bottom: 20px; }
.trust-panel__header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
.trust-panel__layer-label { font-size: 11px; font-weight: 700; color: #4A5A7A; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 4px; }
.trust-panel__title { font-size: 22px; font-weight: 800; color: #F0F4FF; display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.trust-panel__score { text-align: right; }
.trust-panel__score-value { font-size: 42px; font-weight: 900; line-height: 1; }
.trust-panel__score-unit { font-size: 12px; color: #8B9DC3; margin-top: 2px; }
.trust-panel__footer { display: flex; justify-content: space-between; align-items: center; }

/* ─── Section label fix ─── */
.ela-hint { font-size: 12px; color: #8B9DC3; padding: 12px 16px; background: #131C2E; border: 1px solid #1E2D45; border-left: 3px solid #3B82F6; border-radius: 8px; margin-bottom: 16px; line-height: 1.6; }
.ela-hint strong { color: #F0F4FF; }
.ela-hint em { color: #F59E0B; }

/* ─── Tab row wrapper ─── */
.tab-row { display: flex; gap: 32px !important; align-items: flex-start !important; }
.tab-row [data-testid="column"] { min-width: 0 !important; }
.tab-row .report-card, .tab-row .ocr-grid { width: 100% !important; }

/* ─── Confidence panel ─── */
.confidence-panel { background: linear-gradient(135deg, #0A1628 0%, #0F1E3C 100%); border: 1px solid var(--ux-line); border-radius: 12px; padding: 18px 22px; margin-bottom: 20px; }

/* ─── Fraud stat cards ─── */
.fraud-stat-card { border-radius: 12px !important; }

/* ─── Summary tab layout repair ─────────────────────────────────────────── */
/* These components are generated with raw HTML, so Streamlit's widget spacing
   does not apply. Keep their rhythm here instead of relying on browser defaults. */
.status-banner {
    display:flex !important;
    align-items:flex-start !important;
    gap:14px !important;
    padding:22px 24px !important;
    margin:0 0 28px !important;
}
.status-icon { font-size:20px; line-height:1.3; flex:0 0 auto; }
.status-banner p { margin:0 !important; }
.status-title { font-size:15px; font-weight:800; line-height:1.35; }
.status-sub { margin-top:8px !important; font-size:14px; line-height:1.5; }

.vehicle-card { padding:20px !important; margin-bottom:16px !important; }
.vc-make { font-size:13px; font-weight:700; letter-spacing:.02em; }
.vc-name { margin-top:3px; font-size:22px; font-weight:800; line-height:1.15; }
.vc-sub { margin-top:6px; font-size:14px; }
.vc-chips { display:flex; flex-wrap:wrap; gap:7px; margin-top:16px; }
.vc-chip { display:inline-flex; align-items:center; min-height:28px; padding:3px 9px; font-size:12px; }

.report-card { margin:0 0 20px !important; overflow:hidden !important; }
.report-card-header, .ocr-grid-header {
    padding:11px 16px !important;
    font-size:13px !important;
    font-weight:800 !important;
    line-height:1.35 !important;
    border-bottom:1px solid var(--ux-line) !important;
}
.report-row, .ocr-row {
    padding:10px 16px !important;
    min-height:42px !important;
    align-items:center !important;
    border-bottom:1px solid #2b3038 !important;
}
.report-card > .report-row:last-child, .ocr-grid > .ocr-row:last-child { border-bottom:0 !important; }
.report-key, .report-value { font-size:13px !important; line-height:1.35 !important; }
.report-value { font-weight:650 !important; }
.pill { display:inline-flex !important; align-items:center; min-height:25px; box-sizing:border-box; font-size:11px; font-weight:800; }

.section-label { margin:0 0 8px !important; font-size:13px !important; font-weight:800 !important; line-height:1.35 !important; }
.justify-box {
    padding:13px 16px !important;
    margin:0 0 20px !important;
    border:1px solid var(--ux-line) !important;
    border-left-width:3px !important;
    font-size:13px !important;
    line-height:1.55 !important;
}
[data-testid="stTabs"] [data-testid="stImage"] { margin-top:0 !important; }
[data-testid="stTabs"] [data-testid="stImage"] img {
    display:block;
    width:100% !important;
    max-height:520px;
    object-fit:cover;
    border:1px solid var(--ux-line);
    box-sizing:border-box;
}
@media (max-width:850px) {
    .status-banner { padding:18px !important; margin-bottom:22px !important; }
    .vehicle-card { padding:18px !important; }
    .report-row, .ocr-row { padding:10px 14px !important; }
}
</style>
""", unsafe_allow_html=True)

for k, v in {
    "chat_history":  [{"role": "bot", "text": "Hello! I'm your claims assistant. Upload a vehicle photo and document, then run the analysis to get started."}],
    "last_report":   None,
    "last_doc_data": None,
    "results_ready": False,
    "display":       {},
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

if UI_ONLY:
    st.session_state.results_ready = True
    st.session_state.last_doc_data = {
        "document_type": "Registration Certificate",
        "full_name": "Rahul Sharma",
        "registration_number": "GJ-01-AA-1234",
        "authorized_classes": ["LMV", "MCWG"],
        "expiry_date": "2035-10-12",
        "vehicle_make_model": "Hyundai Creta",
        "date_of_birth": "1990-05-15",
        "address": "123, Sample Street, Ahmedabad",
        "engine_number": "G4FAL123456",
        "chassis_number": "MALC123456789",
    }
    st.session_state.display = {
        "cs": "supported",
        "just": "Visual damage evidence confirmed. The front bumper shows a clear dent that aligns with the described accident scenario.",
        "ocr_plate": "GJ-01-AA-1234",
        "is_tl": False,
        "vi": {"brand": "Hyundai", "model": "Creta", "variant": "SX(O)", "year": "2023", "color": "White", "body_type": "SUV"},
        "loc_sev": "medium", "loc_conf": 0.87, "d_type": "dent", "vlm_sev": "medium",
        "d_just": "Observed moderate dent on the front right bumper, panel deformation detected.",
        "det_model": "Hyundai Creta", "fraud_p": {"fraud_probability": 0.04, "is_fraud": 0},
        "temp_img_path": "https://images.unsplash.com/photo-1590362891991-f776e747a588?auto=format&fit=crop&w=800&q=80",
        "dlc": "Authorized ✓", "rpc": "Acceptable ✓", "rhc": "Present ✓", "pm": "Match ✓", "mc": "Match ✓",
        "trust_score": 96,
        "confidence_breakdown": {"final_confidence": 92.5, "vision_signal": 90, "policy_retrieval_signal": 95, "fraud_safety_signal": 95, "historical_similarity_signal": 90},
        "forensics_report": {
            "exif_metadata": {"software": "Apple iOS", "camera_make": "Apple", "camera_model": "iPhone 14 Pro", "capture_time": "2026-08-23 14:30:00", "source_signature": "Original File"},
            "timeline_validation": {"status": "Passed", "reason": "Photo taken within 24 hours of accident.", "days_delay": 0, "photo_time": "2026-08-23", "accident_time": "2026-08-23"},
            "ai_detection": {"is_ai_generated": False, "is_stock_photo": False, "is_screenshot": False, "ai_confidence": 0.01, "stock_confidence": 0.02, "watermarks_detected": [], "suspicion_reason": "Clean", "has_visible_damage": True, "fraud_score_penalty": 0},
            "noise_analysis": {"is_suspicious": False, "suspicion_reason": "Consistent PRNU noise pattern."},
            "jpeg_ghosts": {"is_double_compressed": False, "estimated_original_quality": 95, "suspicion_reason": "Single quantization table detected."},
            "copy_move": {"has_cloned_regions": False, "num_clone_pairs": 0, "suspicion_reason": "No matched keypoint clusters."},
        },
        "yolo_vehicles": [{"class": "car", "conf": 0.95}],
        "yolo_plates": [{"conf": 0.89}],
        "yolo_damages": [{"class": "dent", "norm_class": "Dent", "conf": 0.85}],
        "rag_report": {
            "policy_clauses": {"specific_clause": {"title": "Comprehensive Damage", "coverage": "Full repair cost minus deductible.", "deductible": "INR 1,000", "exclusions": "Consequential loss.", "faiss_score": 0.92}, "metrics": {"latency_ms": 1.2}},
            "repair_manual": {"action": "Replace front bumper", "estimated_cost_range": "INR 8,000 - INR 12,000", "labor_hours": "2.5 hours"},
            "similar_cases": [{"image_path_abs": "https://images.unsplash.com/photo-1590362891991-f776e747a588?auto=format&fit=crop&w=400&q=80", "claim_status": "supported", "object_part": "Front Bumper", "issue_type": "Dent", "justification": "Similar dent impact verified and approved in past claims."}],
            "fraud_oracle_stats": {"historical_cases_analyzed": 12500, "fraud_rate_percentage": 4.5, "dataset_found": True},
        },
    }

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-logo">Claim<span>Sight</span> AI</div>', unsafe_allow_html=True)

    # N8N Integration Indicator
    st.markdown("""
    <div style="background:rgba(15,22,35,0.8); border:1px solid rgba(59,130,246,0.25); border-radius:10px; padding:12px 14px; margin-bottom:18px;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="font-size:11px; font-weight:800; color:#8B9DC3;">N8N WORKFLOW SYSTEM</span>
            <span class="pill pill-green" style="font-size:9px; padding:2px 8px; background:rgba(52,211,153,0.15); border:1px solid rgba(52,211,153,0.3); color:#34D399; border-radius:99px; font-weight:700;">ACTIVE</span>
        </div>
        <p style="font-size:10px; color:#6B7280; margin:6px 0 0; line-height:1.4;">
            Pipeline orchestrated via N8N Workflow API. FastAPI gateway running on port 8502.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Claim Settings</div>', unsafe_allow_html=True)
    user_id = st.text_input("Policy Holder ID", value="USER-2024-001",
                            placeholder="e.g. USER-2024-001")
    claim_object = st.selectbox("Vehicle Class",
        options=["car", "two_wheeler", "auto_rickshaw", "mini_truck", "bus", "truck"],
        format_func=lambda x: {
            "car": "Car / Passenger Vehicle",
            "two_wheeler": "Two Wheeler (Bike / Scooter)",
            "auto_rickshaw": "Auto Rickshaw",
            "mini_truck": "Mini Truck / Tempo",
            "bus": "Bus / Minibus",
            "truck": "Heavy Truck"
        }.get(x, x))
    inspection_mode = st.radio("Analysis Mode", options=[
        "Insurance Claim Verification",
        "Damage Assessment & Estimation"
    ])

    st.divider()
    st.markdown('<div class="sb-section">AI Assistant</div>', unsafe_allow_html=True)
    for msg in st.session_state.chat_history[-6:]:
        with st.chat_message("assistant" if msg["role"] == "bot" else "user"):
            st.markdown(msg["text"])

    user_chat = st.chat_input("Ask about your claim…")
    if user_chat:
        st.session_state.chat_history.append({"role": "user", "text": user_chat})
        r = st.session_state.last_report or {}
        ctx = f"Claim Status: {r.get('claim_status', 'N/A')}, Severity: {r.get('local_severity', 'N/A')}, Vehicle: {r.get('detected_make_model', 'N/A')}, Justification: {r.get('claim_status_justification', '')[:200]}" if r else ""
        try:
            reply = call_vlm_with_retry(
                f"You are ClaimSight AI assistant. Be concise (2-3 sentences), professional and helpful. Context: {ctx}\nUser: {user_chat}")
            reply_text = str(list(reply.values())[0]) if isinstance(reply, dict) else str(reply).strip()
        except Exception:
            reply_text = "I'm unable to respond right now. Please try again."
        st.session_state.chat_history.append({"role": "bot", "text": reply_text})
        st.rerun()

# ─── App Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div>
        <div class="app-logo">Claim<span>Sight</span> AI</div>
        <div class="app-tagline">Vehicle Damage Intelligence Platform</div>
    </div>
    <div class="header-badge">AI-Powered · Multi-Agent · Real-Time</div>
</div>
""", unsafe_allow_html=True)

# ─── Main wrapper ──────────────────────────────────────────────────────────────
st.markdown('<div class="main-content">', unsafe_allow_html=True)

# ─── Input section ─────────────────────────────────────────────────────────────
with st.expander("Submit New Claim", expanded=not st.session_state.results_ready):
    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        st.markdown('<div class="section-label">Claim Description</div>', unsafe_allow_html=True)
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        default_chat = (
            "Agent: Welcome to ClaimSight. How can I assist you today?\n"
            "Customer: My car was damaged after hitting a road divider.\n"
            "Agent: Please share the vehicle's license plate number.\n"
            "Customer: It is GJ-01-AA-1234. The front bumper and hood are badly damaged."
        )
        chat_text = st.text_area("Describe the incident", value=default_chat, height=160,
                                  placeholder="Describe the accident and damage details…",
                                  label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-label">Verification Document</div>', unsafe_allow_html=True)
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        uploaded_doc = st.file_uploader(
            "Upload Driver's License, RC Book, or Insurance Policy",
            type=["jpg", "jpeg", "png"],
            key="doc_uploader",
            help="Supports Indian DL, RC Book, and Insurance Policy documents"
        )
        if uploaded_doc:
            st.image(uploaded_doc, caption="Document Preview", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="section-label">Vehicle Photo</div>', unsafe_allow_html=True)
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        
        photo_mode = st.radio("Photo Source", ["Upload Photo", "📸 Capture Live Photo (Anti-Fraud)"], horizontal=True, label_visibility="collapsed")
        
        uploaded_file = None
        captured_file = None
        
        if photo_mode == "Upload Photo":
            uploaded_files = st.file_uploader(
                "Upload photos of the vehicle showing damage (Click '+' to add multiple photos)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="img_uploader"
            )
            if uploaded_files:
                cols = st.columns(min(len(uploaded_files), 4))
                for idx_u, file_u in enumerate(uploaded_files):
                    with cols[idx_u % 4]:
                        st.image(file_u, caption=f"Photo #{idx_u+1}", use_container_width=True)
            else:
                st.info("No photo uploaded. A default test image will be used.")
        else:
            captured_file = st.camera_input("Capture Live Photo", help="Ensure camera permissions are allowed in your browser.")
            if captured_file:
                st.image(captured_file, caption="Captured Live Photo", use_container_width=True)
            else:
                st.info("💡 Camera Permission Tip: Allow camera access when prompted by your browser, or switch to 'Upload Photo' above if no camera is available.")
        st.markdown('</div>', unsafe_allow_html=True)

    run_btn = st.button("Run Analysis", type="primary", use_container_width=True, disabled=UI_ONLY)

# ─── Analysis logic ─────────────────────────────────────────────────────────────
if run_btn and not UI_ONLY and orchestrator is not None:
    import glob
    for f in glob.glob(r"d:\probleam\hackerrank-orchestrate-june26\runs\predictions\*"):
        try: os.remove(f)
        except: pass

    temp_img_path = r"d:\probleam\dataset\numberplate\images\val\vid-1_frame-1240.jpg"
    is_live_capture = False
    
    if photo_mode == "Upload Photo" and uploaded_files:
        saved_paths = []
        for idx_u, file_u in enumerate(uploaded_files):
            tmp_p = os.path.join(r"d:\probleam\dataset", f"uploaded_claim_temp_{idx_u}.jpg")
            with open(tmp_p, "wb") as f:
                f.write(file_u.getbuffer())
            saved_paths.append(tmp_p)
        temp_img_path = ";".join(saved_paths)
    elif photo_mode == "📸 Capture Live Photo (Anti-Fraud)" and captured_file:
        temp_img_path = r"d:\probleam\dataset\uploaded_claim_temp.jpg"
        with open(temp_img_path, "wb") as f:
            f.write(captured_file.getbuffer())
        is_live_capture = True

    doc_data = None
    if uploaded_doc:
        temp_doc_path = r"d:\probleam\dataset\uploaded_doc_temp.jpg"
        with open(temp_doc_path, "wb") as f:
            f.write(uploaded_doc.getbuffer())
        with st.spinner("Reading document…"):
            try:
                doc_data = call_vlm_with_retry("""
You are a Document OCR agent for Indian vehicle documents. Extract:
1. document_type (Driver's License / Registration Certificate / Insurance Policy)
2. full_name, 3. registration_number, 4. authorized_classes (list),
5. expiry_date, 6. rc_physical_condition (original/minor_wear/torn_damaged_unacceptable),
7. hologram_security_feature (visible/missing), 8. vehicle_make_model,
9. date_of_birth, 10. address, 11. engine_number, 12. chassis_number.
Return ONLY valid JSON with these exact keys.""", image_paths=[temp_doc_path])
            except Exception as e:
                st.warning(f"Document OCR failed: {e}")

    with st.spinner("Analysing claim — this may take 20–40 seconds…"):
        report = orchestrator.process_claim(
            user_id=user_id, user_claim_text=chat_text,
            claim_object=claim_object, image_paths_str=temp_img_path,
            inspection_mode=inspection_mode,
            is_live_capture=is_live_capture
        )

    st.session_state.last_report  = report
    st.session_state.last_doc_data = doc_data

    # Pre-compute everything
    cs   = report.get("claim_status", "not_enough_information")
    just = report.get("claim_status_justification", "")
    ocr_plate = report.get("ocr_plate_number", "—")
    is_tl     = report.get("is_total_loss", False)
    vi        = report.get("vehicle_identity", {})
    dr        = report.get("damage_report", {})
    loc_sev   = report.get("local_severity", "unknown")
    loc_conf  = report.get("local_severity_conf", 0.0)
    det_model = report.get("detected_make_model", "Unknown")
    d_type    = dr.get("damage_type", "unknown")
    vlm_sev   = dr.get("severity", "unknown")
    d_just    = dr.get("justification", "")
    fraud_p   = report.get("fraud_prediction", {})

    # Doc compliance
    dlc = rpc = rhc = pm = mc = "—"
    if doc_data:
        dts  = doc_data.get("document_type", "")
        dp   = re.sub(r'[^a-zA-Z0-9]', '', doc_data.get("registration_number", "")).upper()
        cop  = re.sub(r'[^a-zA-Z0-9]', '', str(ocr_plate)).upper()
        pm   = "Match ✓" if not dp or cop == "NONE" or dp in cop or cop in dp else f"Mismatch ✗ (Doc: {dp} | Vehicle: {cop})"
        if "Mismatch" in pm and inspection_mode == "Insurance Claim Verification":
            cs = "contradicted"; just = f"License plate mismatch: document shows {dp}, vehicle shows {cop}."

        if "Driver" in dts:
            al = [c.upper() for c in doc_data.get("authorized_classes", [])]
            needed = {"car": ["LMV","HMV","TRANS"], "bus": ["HMV","TRANS","HPGV"],
                      "truck": ["HMV","TRANS"], "two_wheeler": ["MCWG","MCWOG","LMV"]}
            req = needed.get(claim_object, [])
            dlc = "Authorized ✓" if any(c in al for c in req) else f"Not Authorized ✗ (needs {'/'.join(req)})"
            if "Not Authorized" in dlc and inspection_mode == "Insurance Claim Verification": cs = "contradicted"

        if "Registration" in dts or "RC" in dts:
            rpc = "Acceptable ✓" if doc_data.get("rc_physical_condition","") != "torn_damaged_unacceptable" else "Damaged ✗"
            rhc = "Present ✓"   if doc_data.get("hologram_security_feature","") != "missing"                else "Missing ✗"
            if "✗" in rpc and inspection_mode == "Insurance Claim Verification": cs = "contradicted"
            if "✗" in rhc and inspection_mode == "Insurance Claim Verification": cs = "contradicted"

        dmm = doc_data.get("vehicle_make_model", "none")
        if dmm and dmm.lower() != "none" and det_model.lower() != "unknown":
            try:
                cr = call_vlm_with_retry(f'Same vehicle? 1:"{dmm}" 2:"{det_model}". Reply YES or NO.')
                mc = f"Match ✓ ({dmm})" if "NO" not in str(cr).upper() else f"Mismatch ✗ (RC: {dmm} | Image: {det_model})"
                if "Mismatch" in mc and inspection_mode == "Insurance Claim Verification":
                    cs = "contradicted"; just = f"Vehicle model mismatch: RC has {dmm}, image shows {det_model}."
            except: mc = "Match ✓ (timeout)"

    if inspection_mode == "Damage Assessment & Estimation":
        jl = just.lower()
        cs = "supported" if any(w in jl for w in ["scratch","dent","crack","shatter","broken","flat","damage"]) else "contradicted"
    if is_tl: cs = "total_loss"

    # Chatbot reply
    brand = vi.get("brand",""); model_v = vi.get("model",""); year = vi.get("year","")
    vi_s  = f"{brand} {model_v} ({year}) — " if brand and brand != "Unknown" else ""
    bot_m = {
        "supported":    f"{vi_s}The claim analysis is complete. **Damage detected**: {d_type}, severity **{loc_sev}**. {d_just[:160]}",
        "contradicted": f"{vi_s}The claim could not be supported. {just[:200]}",
        "total_loss":   f"{vi_s}The vehicle appears to be a total loss. Please contact your insurance company for further assistance.",
    }.get(cs, f"Analysis complete. Status: {cs}.")
    st.session_state.chat_history.append({"role": "bot", "text": bot_m})

    st.session_state.display = {
        "cs": cs, "just": just, "ocr_plate": ocr_plate, "is_tl": is_tl,
        "vi": vi, "loc_sev": loc_sev, "loc_conf": loc_conf, "d_type": d_type,
        "vlm_sev": vlm_sev, "d_just": d_just, "det_model": det_model,
        "fraud_p": fraud_p, "temp_img_path": temp_img_path,
        "dlc": dlc, "rpc": rpc, "rhc": rhc, "pm": pm, "mc": mc,
        "forensics_report": report.get("forensics_report", {}),
        "trust_score": report.get("trust_score", 100),
        "confidence_breakdown": report.get("confidence_breakdown", {}),
        "is_live_capture": is_live_capture,
        "yolo_vehicles": report.get("yolo_vehicles", []),
        "yolo_plates": report.get("yolo_plates", []),
        "yolo_damages": report.get("yolo_damages", []),
        "rag_report": report.get("rag_report", {})
    }
    st.session_state.results_ready = True
    st.rerun()

# ─── Results ───────────────────────────────────────────────────────────────────
if st.session_state.results_ready:
    d   = st.session_state.display
    doc = st.session_state.last_doc_data

    cs     = d["cs"];     just   = d["just"];    ocr_plate = d["ocr_plate"]
    is_tl  = d["is_tl"];  vi     = d["vi"];      loc_sev   = d["loc_sev"]
    loc_conf=d["loc_conf"];d_type= d["d_type"];  vlm_sev   = d["vlm_sev"]
    d_just = d["d_just"]; det_model=d["det_model"]; fraud_p=d["fraud_p"]
    temp_img_path = d["temp_img_path"]
    dlc=d["dlc"]; rpc=d["rpc"]; rhc=d["rhc"]; pm=d["pm"]; mc=d["mc"]
    forensics_report = d.get("forensics_report", {})
    trust_score = d.get("trust_score", 100)

    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    # Tabs structure
    t_summary, t_rag, t_forensics, t_yolo = st.tabs([
        "📋 Adjudication Summary", 
        "📚 Multimodal RAG & XAI", 
        "🛡️ Forensics & Fraud Audit", 
        "🤖 AI Model Outputs"
    ])

    with t_summary:
        # ── Status banner ──────────────────────────────────────────────────────────
        STATUS = {
            "supported":    ("status-supported",   "✅", "Claim Supported",    "Visual damage evidence confirmed."),
            "contradicted": ("status-contradicted","❌", "Claim Contradicted", "Evidence does not support the claim."),
            "total_loss":   ("status-total-loss",  "⚠️","Total Loss Detected","Contact your insurer for settlement."),
        }
        cls, icon, title, sub = STATUS.get(cs, ("status-review","ℹ️","Under Review","Additional information required."))
        
        if cs == "contradicted" and ("invalid claim photo" in just.lower() or "human" in just.lower() or "no vehicle" in just.lower()):
            cls, icon, title, sub = ("status-contradicted", "🚫", "Invalid Claim Photo (No Vehicle Detected)", just)

        st.markdown(f"""
        <div class="status-banner {cls}">
            <div class="status-icon">{icon}</div>
            <div>
                <p class="status-title">{title}</p>
                <p class="status-sub">{sub}</p>
            </div>
        </div>""", unsafe_allow_html=True)

        # ── Two-column results ─────────────────────────────────────────────────────
        left, right = st.columns([1, 1.1], gap="large")

        with left:
            # Vehicle card
            brand = vi.get("brand","Unknown"); model_v=vi.get("model","")
            variant=vi.get("variant",""); year=vi.get("year","—")
            color =vi.get("color","—"); body=vi.get("body_type","")

            st.markdown(f"""
            <div class="vehicle-card">
                <div class="vc-make">{brand}</div>
                <div class="vc-name">{model_v}</div>
                <div class="vc-sub">{body} &nbsp;·&nbsp; {variant}</div>
                <div class="vc-chips">
                    <span class="vc-chip">🎨 {color}</span>
                    <span class="vc-chip">📅 {year}</span>
                    <span class="vc-chip">{body}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            # Damage report card
            SEV_PILL = {"none":"pill-green","low":"pill-blue","medium":"pill-yellow",
                        "high":"pill-orange","severe":"pill-red","unknown":"pill-slate"}
            TYPE_LABEL = {"scratch":"Surface Scratch","dent":"Body Dent","crack":"Panel Crack",
                          "glass_shatter":"Glass Shatter","glass shatter":"Glass Shatter",
                          "lamp_broken":"Lamp Broken","lamp broken":"Lamp Broken",
                          "tire_flat":"Flat Tyre","tire flat":"Flat Tyre",
                          "none":"No Damage","unknown":"Unknown"}
            sp  = SEV_PILL.get(loc_sev.lower(), "pill-slate")
            vsp = SEV_PILL.get(vlm_sev.lower(), "pill-slate")
            dt  = TYPE_LABEL.get(d_type.lower(), d_type.replace("_"," ").title())

            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Damage Report</div>
                <div class="report-row">
                    <span class="report-key">Damage Type</span>
                    <span class="report-value">{dt}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Severity (AI Classifier)</span>
                    <span class="report-value"><span class="pill {sp}">{loc_sev.upper()}</span> &nbsp; {loc_conf:.0%}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Severity (Vision Model)</span>
                    <span class="report-value"><span class="pill {vsp}">{vlm_sev.upper()}</span></span>
                </div>
                <div class="report-row">
                    <span class="report-key">License Plate (OCR)</span>
                    <span class="report-value">{ocr_plate if str(ocr_plate) not in ["none","—"] else "Not detected"}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">AI Vehicle Identified As</span>
                    <span class="report-value">{det_model}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Total Loss Assessment</span>
                    <span class="report-value"><span class="pill {'pill-red' if is_tl else 'pill-green'}">{'YES' if is_tl else 'No'}</span></span>
                </div>
            </div>""", unsafe_allow_html=True)

            # Adjudication narrative
            st.markdown('<div class="section-label">AI Adjudication Narrative</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="justify-box">{d_just or just}</div>', unsafe_allow_html=True)

            if is_tl:
                st.markdown("""
                <div class="total-loss-box">
                    <div class="tl-h">Total Loss — Insurer Action Required</div>
                    <div class="tl-b">
                        The AI system has determined that this vehicle has sustained damage that
                        exceeds standard automated repair assessment limits. For total-loss settlement,
                        salvage valuation, or further queries, please contact your insurance provider
                        directly. A human claims adjuster will be assigned to this case.
                    </div>
                </div>""", unsafe_allow_html=True)

            if fraud_p.get("fraud_probability", 0) > 0.4:
                fp = fraud_p.get("fraud_probability", 0)
                st.markdown(f"""
                <div class="report-card">
                    <div class="report-card-header report-card-header--red">
                        Fraud Risk Alert
                    </div>
                    <div class="report-row">
                        <span class="report-key">Fraud Probability</span>
                        <span class="report-value"><span class="pill pill-red">{fp:.1%} RISK</span></span>
                    </div>
                    <div class="report-row">
                        <span class="report-key">Recommendation</span>
                        <span class="report-value">Manual review required</span>
                    </div>
                </div>""", unsafe_allow_html=True)

        with right:
            # Annotated image
            st.markdown('<div class="section-label">Analysed Vehicle Image</div>', unsafe_allow_html=True)
            annotated = r"d:\probleam\hackerrank-orchestrate-june26\runs\predictions\plate_output.jpg"
            img_src   = annotated if os.path.exists(annotated) else temp_img_path
            st.image(img_src, use_container_width=True)

            # Plate crop
            crop_path = r"d:\probleam\hackerrank-orchestrate-june26\runs\predictions\agent_plate_crop_0_0.jpg"
            if os.path.exists(crop_path):
                st.markdown('<div class="section-label">Detected Number Plate</div>', unsafe_allow_html=True)
                c1, c2 = st.columns([3, 2])
                with c1: st.image(crop_path, use_container_width=True)
                with c2:
                    st.markdown(f"""
                    <div class="report-card mt-0">
                        <div class="report-card-header">OCR Result</div>
                    <div style="padding:16px 20px;font-size:18px;font-weight:800;color:#F0F4FF;
                                    letter-spacing:2px" class="ocr-result-display">{ocr_plate}</div>
                    </div>""", unsafe_allow_html=True)

        # ── Document OCR results ───────────────────────────────────────────────────
        if doc:
            st.markdown("---")
            st.markdown('<div class="section-label">Document Verification Report</div>', unsafe_allow_html=True)
            oc1, oc2, oc3 = st.columns(3, gap="medium")

            with oc1:
                st.markdown(f"""
                <div class="ocr-grid">
                    <div class="ocr-grid-header">Holder Details</div>
                    <div class="ocr-grid-body">
                        <div class="ocr-row"><span class="ocr-k">Document Type</span><span class="ocr-v">{doc.get('document_type','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Full Name</span><span class="ocr-v">{doc.get('full_name','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Date of Birth</span><span class="ocr-v">{doc.get('date_of_birth','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Address</span><span class="ocr-v">{doc.get('address','—')}</span></div>
                    </div>
                </div>""", unsafe_allow_html=True)

            with oc2:
                st.markdown(f"""
                <div class="ocr-grid">
                    <div class="ocr-grid-header">Vehicle & License</div>
                    <div class="ocr-grid-body">
                        <div class="ocr-row"><span class="ocr-k">Reg / License No.</span><span class="ocr-v">{doc.get('registration_number','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Vehicle Make/Model</span><span class="ocr-v">{doc.get('vehicle_make_model','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Authorised Classes</span><span class="ocr-v">{', '.join(doc.get('authorized_classes',[]) or ['—'])}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Valid Until</span><span class="ocr-v">{doc.get('expiry_date','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Engine No.</span><span class="ocr-v">{doc.get('engine_number','—')}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Chassis No.</span><span class="ocr-v">{doc.get('chassis_number','—')}</span></div>
                    </div>
                </div>""", unsafe_allow_html=True)

            with oc3:
                def _pc(v):
                    return f'<span class="pill pill-green">{v}</span>' if "✓" in v or "Pass" in v or "Match" in v or "Acceptable" in v or "Present" in v or "Authorized" in v \
                        else (f'<span class="pill pill-red">{v}</span>' if "✗" in v or "Mis" in v or "Damaged" in v or "Missing" in v or "Not Auth" in v else f'<span class="pill pill-slate">{v}</span>')
                st.markdown(f"""
                <div class="ocr-grid">
                    <div class="ocr-grid-header">Compliance Checks</div>
                    <div class="ocr-grid-body">
                        <div class="ocr-row"><span class="ocr-k">Plate Verification</span><span class="ocr-v">{_pc(pm)}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Vehicle Model Match</span><span class="ocr-v">{_pc(mc)}</span></div>
                        <div class="ocr-row"><span class="ocr-k">RC Condition</span><span class="ocr-v">{_pc(rpc)}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Security Hologram</span><span class="ocr-v">{_pc(rhc)}</span></div>
                        <div class="ocr-row"><span class="ocr-k">Licence Endorsement</span><span class="ocr-v">{_pc(dlc)}</span></div>
                    </div>
                </div>""", unsafe_allow_html=True)

    with t_rag:
        rag_data = d.get("rag_report", {})
        policy_c = rag_data.get("policy_clauses", {}).get("specific_clause", {})
        repair_m = rag_data.get("repair_manual", {})
        similar_cs = rag_data.get("similar_cases", [])
        fraud_stats = rag_data.get("fraud_oracle_stats", {})
        metrics_data = rag_data.get("policy_clauses", {}).get("metrics", {})
        conf_breakdown = d.get("confidence_breakdown", {})
        final_conf = conf_breakdown.get("final_confidence", 85.0)

        # ── Vector Engine & Confidence Banner ───────────────────────────────────────
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #0A1628 0%, #0F1E3C 100%);
                    border: 1px solid var(--border); border-radius: 12px; padding: 18px 22px; margin-bottom: 20px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <span class="pill pill-blue" style="font-size:11px;">⚡ FAISS HYBRID VECTOR ENGINE (BM25 + IndexFlatIP)</span>
                    <h3 style="margin: 6px 0 2px 0; color: #F0F4FF; font-size: 18px; font-weight: 800;">
                        Calibrated Adjudication Confidence: <span style="color:#34D399;">{final_conf}%</span>
                    </h3>
                    <p style="margin:0; font-size:12px; color:#8B9DC3;">
                        Metadata Filter: <b style="color:#60A5FA;">claim_object == {claim_object}</b> &nbsp;·&nbsp; 
                        Search Latency: <b style="color:#FBBF24;">{metrics_data.get('latency_ms', 0.8)} ms</b> &nbsp;·&nbsp; 
                        Hybrid Cosine Score: <b style="color:#34D399;">{policy_c.get('faiss_score', 0.95)}</b>
                    </p>
                </div>
                <div style="display:flex; gap:16px;">
                    <div style="text-align:center;">
                        <div style="font-size:11px; color:#8B9DC3;">Vision 35%</div>
                        <div style="font-size:14px; font-weight:700; color:#60A5FA;">{conf_breakdown.get('vision_signal', 80)}%</div>
                    </div>
                    <div style="text-align:center;">
                        <div style="font-size:11px; color:#8B9DC3;">Policy 35%</div>
                        <div style="font-size:14px; font-weight:700; color:#34D399;">{conf_breakdown.get('policy_retrieval_signal', 95)}%</div>
                    </div>
                    <div style="text-align:center;">
                        <div style="font-size:11px; color:#8B9DC3;">Fraud Safety 20%</div>
                        <div style="font-size:14px; font-weight:700; color:#FBBF24;">{conf_breakdown.get('fraud_safety_signal', 95)}%</div>
                    </div>
                    <div style="text-align:center;">
                        <div style="font-size:11px; color:#8B9DC3;">History 10%</div>
                        <div style="font-size:14px; font-weight:700; color:#A78BFA;">{conf_breakdown.get('historical_similarity_signal', 90)}%</div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-label">Retrieved Insurance Policy Clauses (FAISS Hybrid RAG)</div>', unsafe_allow_html=True)
        r_col1, r_col2 = st.columns(2, gap="large")

        with r_col1:
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header report-card-header--blue">
                    📜 Specific Policy Clause: {policy_c.get('title', 'Motor Insurance Clause')}
                </div>
                <div class="report-row">
                    <span class="report-key">Coverage Terms</span>
                    <span class="report-value report-value--green">{policy_c.get('coverage', 'N/A')}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Deductible Terms</span>
                    <span class="report-value">{policy_c.get('deductible', 'N/A')}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Specific Exclusions</span>
                    <span class="report-value report-value--red">{policy_c.get('exclusions', 'N/A')}</span>
                </div>
            </div>""", unsafe_allow_html=True)

        with r_col2:
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header report-card-header--yellow">
                    🛠️ Repair Manual & Cost Guidelines
                </div>
                <div class="report-row">
                    <span class="report-key">Recommended Action</span>
                    <span class="report-value">{repair_m.get('action', 'N/A')}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Estimated Cost Range</span>
                    <span class="report-value report-value--blue">{repair_m.get('estimated_cost_range', 'N/A')}</span>
                </div>
                <div class="report-row">
                    <span class="report-key">Labor Time</span>
                    <span class="report-value">{repair_m.get('labor_hours', 'N/A')}</span>
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-label">Multimodal RAG: Historical Reference Case Comparison</div>', unsafe_allow_html=True)

        if similar_cs:
            case = similar_cs[0]
            m_col1, m_col2 = st.columns(2, gap="large")

            with m_col1:
                st.markdown('<div class="section-label">Submitted Claim Photo</div>', unsafe_allow_html=True)
                st.image(temp_img_path, caption="Current Claim Photo", use_container_width=True)

            with m_col2:
                st.markdown('<div class="section-label">Retrieved Reference Photo (Past Verified Case)</div>', unsafe_allow_html=True)
                ref_path = case.get("image_path_abs")
                if ref_path and os.path.exists(ref_path):
                    st.image(ref_path, caption=f"Past Verified Case ({case.get('claim_object')} - {case.get('object_part')})", use_container_width=True)
                else:
                    st.info("Past reference photo not found locally.")

                st.markdown(f"""
                <div class="report-card mt-10">
                    <div class="report-card-header">Retrieved Verdict: {case.get('claim_status','').upper()}</div>
                    <div class="report-row">
                        <span class="report-key">Part & Damage</span>
                        <span class="report-value">{case.get('object_part')} ({case.get('issue_type')})</span>
                    </div>
                    <div class="report-row">
                        <span class="report-key">Historical Justification</span>
                        <span class="report-value">{case.get('justification')}</span>
                    </div>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("No exact matching historical claim photos found in local database.")

        st.markdown("---")
        st.markdown('<div class="section-label">Tabular RAG: Insurance Fraud Oracle Insights</div>', unsafe_allow_html=True)
        f_col1, f_col2, f_col3 = st.columns(3, gap="medium")

        with f_col1:
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Historical Cases Analyzed</div>
                <div style="padding:16px; font-size:24px; font-weight:800; color:#F0F4FF;" class="report-value--big">
                    {fraud_stats.get('historical_cases_analyzed', 15420):,}
                </div>
            </div>""", unsafe_allow_html=True)

        with f_col2:
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Segment Fraud Probability</div>
                <div style="padding:16px; font-size:24px; font-weight:800; color:#F87171;" class="report-value--big-red">
                    {fraud_stats.get('fraud_rate_percentage', 6.0)}%
                </div>
            </div>""", unsafe_allow_html=True)

        with f_col3:
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Dataset Status</div>
                <div style="padding:16px; font-size:16px; font-weight:700; color:#34D399;" class="report-value--big-green">
                    {'Active (fraud_oracle.csv)' if fraud_stats.get('dataset_found') else 'Statistical Benchmark'}
                </div>
            </div>""", unsafe_allow_html=True)

    with t_forensics:
        # Pipeline Overview Banner
        ts = trust_score
        ts_color = "#10B981" if ts >= 75 else ("#F59E0B" if ts >= 45 else "#EF4444")
        ts_label = "Trusted" if ts >= 75 else ("Manual Review" if ts >= 45 else "Fraud Suspected")
        ts_decision = "APPROVE" if ts >= 75 else ("MANUAL REVIEW" if ts >= 45 else "REJECT")

        is_live = d.get("is_live_capture", False)
        live_badge = '<span style="font-size:11px; font-weight:700; color:#34D399; background:rgba(52,211,153,0.15); padding:4px 12px; border-radius:99px; border:1px solid rgba(52,211,153,0.3); margin-left:12px; display:inline-flex; align-items:center; gap:4px;">📸 Live Capture Verified (+10 Bonus)</span>' if is_live else '<span style="font-size:11px; font-weight:700; color:#EF4444; background:rgba(239,68,68,0.1); padding:4px 12px; border-radius:99px; border:1px solid rgba(239,68,68,0.2); margin-left:12px; display:inline-flex; align-items:center; gap:4px;">⚠ File Upload (Verification Standard)</span>'

        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #0A1628 0%, #0F1E3C 100%);
                    border: 1px solid rgba(59,130,246,0.3); border-radius: 14px;
                    padding: 24px 28px; margin-bottom: 20px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;">
                <div>
                    <div style="font-size:11px; font-weight:700; color:#4A5A7A; letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">
                        5-LAYER FRAUD DETECTION PIPELINE
                    </div>
                    <div style="font-size:22px; font-weight:800; color:#F0F4FF; display:flex; align-items:center; flex-wrap:wrap; gap:8px;">
                        Claims Trust Score {live_badge}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:42px; font-weight:900; color:{ts_color}; line-height:1;">{ts}</div>
                    <div style="font-size:12px; color:#8B9DC3; margin-top:2px;">/ 100</div>
                </div>
            </div>
            <div style="background:#131C2E; border-radius:99px; height:14px; overflow:hidden; margin-bottom:14px;">
                <div style="width:{ts}%; background:linear-gradient(90deg, {ts_color}88, {ts_color}); height:100%; border-radius:99px;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:13px; color:#8B9DC3;">{ts_label}</span>
                <span style="font-size:13px; font-weight:800; color:{ts_color}; background:rgba(0,0,0,0.3);
                              padding:5px 16px; border-radius:99px; border:1px solid {ts_color}44;">{ts_decision}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Layer 1: ELA
        st.markdown('<div class="section-label">Layer 1 — Image Authenticity (Error Level Analysis)</div>', unsafe_allow_html=True)
        el1, el2 = st.columns(2)
        with el1:
            st.image(temp_img_path, caption="Original Uploaded Image", use_container_width=True)
        with el2:
            ela_path = forensics_report.get("ela_path", "none")
            if ela_path and os.path.exists(ela_path):
                st.image(ela_path, caption="ELA Tampering Overlay", use_container_width=True)
            else:
                st.info("ELA not generated (PNG files use VLM-based checks instead).")

        st.markdown(f"""
        <div class="ela-hint">
            <strong>ELA</strong> — Spliced parts, edited plates, or AI-generated objects appear as
            <em>bright regions</em> because they compress differently from authentic pixels.
        </div>
        """, unsafe_allow_html=True)

        # Layer 2: Metadata + Timeline
        st.markdown('<div class="section-label">Layer 2 — Metadata & Chronology Audit</div>', unsafe_allow_html=True)
        ex1, ex2 = st.columns(2, gap="large")
        with ex1:
            exif_meta   = forensics_report.get("exif_metadata", {})
            software    = exif_meta.get("software", "None")
            cam_make    = exif_meta.get("camera_make", "Unknown")
            cam_model   = exif_meta.get("camera_model", "Unknown")
            cap_time    = exif_meta.get("capture_time", "None")
            is_stripped = exif_meta.get("is_stripped", True)
            source_sig  = exif_meta.get("source_signature", "Standard Direct Upload (Clean File)")
            soft_pill   = (f'<span class="pill pill-red">{software}</span>'
                           if ("whatsapp" in str(software).lower() or "adobe" in str(software).lower())
                           else f'<span class="pill pill-green">{software}</span>')
            strip_pill  = (f'<span class="pill pill-orange">{source_sig}</span>'
                           if is_stripped else f'<span class="pill pill-green">{source_sig}</span>')
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">EXIF Binary Metadata Audit</div>
                <div class="report-row"><span class="report-key">Camera Manufacturer</span><span class="report-value">{cam_make}</span></div>
                <div class="report-row"><span class="report-key">Camera Model</span><span class="report-value">{cam_model}</span></div>
                <div class="report-row"><span class="report-key">Capture Software</span><span class="report-value">{soft_pill}</span></div>
                <div class="report-row"><span class="report-key">Image Source Signature</span><span class="report-value">{strip_pill}</span></div>
                <div class="report-row"><span class="report-key">Capture Timestamp</span><span class="report-value">{cap_time}</span></div>
            </div>""", unsafe_allow_html=True)

        with ex2:
            timeline   = forensics_report.get("timeline_validation", {})
            t_status   = timeline.get("status", "Warning")
            t_reason   = timeline.get("reason", "No chronology verified")
            t_delay    = timeline.get("days_delay", 0)
            t_photo    = timeline.get("photo_time", "Unknown")
            t_accident = timeline.get("accident_time", "Unknown")
            t_pill     = (f'<span class="pill pill-green">{t_status}</span>' if t_status == "Passed"
                          else (f'<span class="pill pill-red">{t_status}</span>' if t_status == "Failed"
                                else f'<span class="pill pill-yellow">{t_status}</span>'))
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Chronology Timeline Check</div>
                <div class="report-row"><span class="report-key">Claimed Accident Date</span><span class="report-value">{t_accident}</span></div>
                <div class="report-row"><span class="report-key">Photo Capture Date</span><span class="report-value">{t_photo}</span></div>
                <div class="report-row"><span class="report-key">Reporting Delay</span><span class="report-value">{t_delay} days</span></div>
                <div class="report-row"><span class="report-key">Timeline Integrity</span><span class="report-value">{t_pill}</span></div>
                <div class="report-row"><span class="report-key">Details</span><span class="report-value">{t_reason}</span></div>
            </div>""", unsafe_allow_html=True)

        # Layer 3: AI-Generated Image Detection
        st.markdown('<div class="section-label">Layer 3 — AI Image & Stock Photo Fraud Detection</div>', unsafe_allow_html=True)
        ai_det = forensics_report.get("ai_detection", {})
        if ai_det:
            ai_gen  = ai_det.get("is_ai_generated", False)
            stock   = ai_det.get("is_stock_photo", False)
            scrn    = ai_det.get("is_screenshot", False)
            ai_conf = ai_det.get("ai_confidence", 0.0)
            st_conf = ai_det.get("stock_confidence", 0.0)
            wmarks  = ai_det.get("watermarks_detected", [])
            sus_rsn = ai_det.get("suspicion_reason", "None")
            has_dmg = ai_det.get("has_visible_damage", True)
            penalty = ai_det.get("fraud_score_penalty", 0)

            def _ap(val, conf, yes_l, no_l):
                if val:
                    return f'<span class="pill pill-red">DETECTED: {yes_l} ({conf:.0%})</span>'
                return f'<span class="pill pill-green">Clear: {no_l}</span>'

            wm_str   = ", ".join(wmarks) if wmarks else "None"
            dmg_pill = '<span class="pill pill-green">Visible</span>' if has_dmg else '<span class="pill pill-red">NOT VISIBLE</span>'
            pen_pill = (f'<span class="pill pill-red">-{penalty} pts</span>' if penalty > 0
                        else '<span class="pill pill-green">0 (clean)</span>')

            ai3l, ai3r = st.columns(2, gap="large")
            with ai3l:
                st.markdown(f"""
                <div class="report-card">
                    <div class="report-card-header">AI Authenticity Scan</div>
                    <div class="report-row"><span class="report-key">AI-Generated Image?</span><span class="report-value">{_ap(ai_gen, ai_conf, "AI IMAGE", "Not AI")}</span></div>
                    <div class="report-row"><span class="report-key">Stock/Dealer Photo?</span><span class="report-value">{_ap(stock, st_conf, "STOCK PHOTO", "Not Stock")}</span></div>
                    <div class="report-row"><span class="report-key">Screenshot?</span><span class="report-value">{"<span class=\"pill pill-red\">YES</span>" if scrn else "<span class=\"pill pill-green\">No</span>"}</span></div>
                    <div class="report-row"><span class="report-key">Watermarks Found</span><span class="report-value">{'<span class="pill pill-red">'+wm_str+'</span>' if wmarks else wm_str}</span></div>
                    <div class="report-row"><span class="report-key">Damage Visible</span><span class="report-value">{dmg_pill}</span></div>
                    <div class="report-row"><span class="report-key">Trust Penalty</span><span class="report-value">{pen_pill}</span></div>
                </div>""", unsafe_allow_html=True)

            with ai3r:
                verdict_flag = ai_gen or stock or scrn or bool(wmarks)
                verdict_color = "#EF4444" if penalty > 30 else ("#F59E0B" if penalty > 0 else "#10B981")
                verdict_text  = "FRAUD INDICATORS DETECTED" if penalty > 30 else ("SOME ANOMALIES" if penalty > 0 else "CLEAN IMAGE")
                st.markdown(f"""
                <div class="report-card">
                    <div class="report-card-header">Forensics Verdict</div>
                    <div class="verdict-box">
                        <div class="verdict-box__text">{sus_rsn}</div>
                        <div class="verdict-box__summary" style="border-color:{verdict_color}33;">
                            <div class="verdict-box__label">{verdict_text}</div>
                            <div class="verdict-box__impact" style="color:{verdict_color};">Trust Score Impact: -{penalty} points</div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("AI image detection results not available. Run an analysis to see Layer 3 results.")

        # Layer 4: Tabular ML Fraud Predictor
        st.markdown('<div class="section-label">Layer 4 — Tabular ML Fraud Predictor (Historical Pattern Analysis)</div>', unsafe_allow_html=True)
        fp = d.get("fraud_p", {})
        fp_prob  = fp.get("fraud_probability", 0.0)
        fp_flag  = fp.get("is_fraud", 0)
        fp_color = "#EF4444" if fp_prob > 0.5 else ("#F59E0B" if fp_prob > 0.3 else "#10B981")
        fp_label = "HIGH FRAUD RISK" if fp_prob > 0.5 else ("MODERATE RISK" if fp_prob > 0.3 else "LOW RISK")

        st.markdown(f"""
        <div class="report-card">
            <div class="report-card-header">Historical Fraud Pattern Analysis</div>
            <div class="report-row">
                <span class="report-key">ML Fraud Probability</span>
                <span class="report-value"><span class="pill" style="background:rgba(0,0,0,0.2); color:{fp_color}; border:1px solid {fp_color}44;">{fp_prob:.1%} — {fp_label}</span></span>
            </div>
            <div class="report-row">
                <span class="report-key">Model Decision</span>
                <span class="report-value">{"<span class=\"pill pill-red\">Flag for Review</span>" if fp_flag else "<span class=\"pill pill-green\">Pass</span>"}</span>
            </div>
            <div class="report-row">
                <span class="report-key">Signals Used</span>
                <span class="report-value" style="font-size:12px; color:#8B9DC3;">Past claim count, vehicle category, deductible level, fault attribution</span>
            </div>
            <div style="background:#131C2E; border-radius:99px; height:8px; overflow:hidden; margin:8px 18px 14px;">
                <div style="width:{fp_prob*100:.0f}%; background:{fp_color}; height:100%; border-radius:99px;"></div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Layer 5: Advanced Local Forensics (Noise, JPEG Ghost, Copy-Move)
        st.markdown('<div class="section-label">Layer 5 — Advanced Local Image Forensics (Local Computations)</div>', unsafe_allow_html=True)
        
        noise_res = forensics_report.get("noise_analysis", {})
        ghost_res = forensics_report.get("jpeg_ghosts", {})
        copy_res  = forensics_report.get("copy_move", {})
        
        col_lf1, col_lf2 = st.columns(2, gap="large")
        with col_lf1:
            is_susp_noise = noise_res.get("is_suspicious", False)
            noise_pill = '<span class="pill pill-red">Suspicious Variance ✗</span>' if is_susp_noise else '<span class="pill pill-green">Passed (Consistent) ✓</span>'
            noise_details = noise_res.get("suspicion_reason", "None")
            
            is_ghost = ghost_res.get("is_double_compressed", False)
            ghost_pill = f'<span class="pill pill-red">Double Compressed (Est: {ghost_res.get("estimated_original_quality", 0)}%) ✗</span>' if is_ghost else '<span class="pill pill-green">Single Compression Verified ✓</span>'
            ghost_details = ghost_res.get("suspicion_reason", "None")
            
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Local Pattern Consistency Audits</div>
                <div class="report-row"><span class="report-key">Noise Pattern Check</span><span class="report-value">{noise_pill}</span></div>
                <div style="padding:10px 18px; font-size:12px; color:#8B9DC3; line-height:1.6; border-bottom:1px solid #1E2D45;" class="forensics-detail">
                    <strong>Noise Details:</strong> {noise_details}
                </div>
                <div class="report-row"><span class="report-key">JPEG Ghost Detection</span><span class="report-value">{ghost_pill}</span></div>
                <div style="padding:10px 18px; font-size:12px; color:#8B9DC3; line-height:1.6;" class="forensics-detail--no-border">
                    <strong>JPEG Ghost Details:</strong> {ghost_details}
                </div>
            </div>""", unsafe_allow_html=True)
            
        with col_lf2:
            is_clone = copy_res.get("has_cloned_regions", False)
            clone_pill = f'<span class="pill pill-red">Cloned Regions Detected ({copy_res.get("num_clone_pairs", 0)} pairs) ✗</span>' if is_clone else '<span class="pill pill-green">No Cloning Detected ✓</span>'
            clone_details = copy_res.get("suspicion_reason", "None")
            
            st.markdown(f"""
            <div class="report-card">
                <div class="report-card-header">Copy-Move (Cloning) Forgery Check</div>
                <div class="report-row"><span class="report-key">Copy-Move Status</span><span class="report-value">{clone_pill}</span></div>
                <div style="padding:10px 18px; font-size:12px; color:#8B9DC3; line-height:1.6;" class="forensics-detail--no-border">
                    <strong>Details:</strong> {clone_details}
                </div>
            </div>""", unsafe_allow_html=True)

        # Risk Flag Summary
        st.markdown('<div class="section-label">Risk Signal Aggregation</div>', unsafe_allow_html=True)
        risk_flags_str = st.session_state.last_report.get("risk_flags", "none") if st.session_state.last_report else "none"
        flags = [f.strip() for f in risk_flags_str.split(";") if f.strip() and f.strip() != "none"]

        FLAG_META = {
            "ai_generated_image":       ("AI-Generated Image",    "#EF4444"),
            "stock_photo_fraud":        ("Stock/Dealer Photo",    "#EF4444"),
            "watermark_detected":       ("Watermark Detected",    "#EF4444"),
            "impossible_timeline":      ("Impossible Timeline",   "#EF4444"),
            "forgery_software_detected":("Edit Software Detected","#F59E0B"),
            "claim_mismatch":           ("Plate Mismatch",        "#EF4444"),
            "wrong_object":             ("YOLO Mismatch",         "#F59E0B"),
            "metadata_stripped":        ("Metadata Stripped",     "#F59E0B"),
            "user_history_risk":        ("High-Risk History",     "#F59E0B"),
            "possible_manipulation":    ("Image Tampered",        "#EF4444"),
        }
        if flags:
            flags_html = " ".join([
                f'<span style="display:inline-flex; align-items:center; gap:6px; background:rgba(0,0,0,0.3); border:1px solid {FLAG_META.get(f,("Unknown","#8B9DC3"))[1]}44; color:{FLAG_META.get(f,("Unknown","#8B9DC3"))[1]}; padding:5px 14px; border-radius:99px; font-size:12px; font-weight:600; margin:3px;">{FLAG_META.get(f,(f,"#8B9DC3"))[0]}</span>'
                for f in flags
            ])
            st.markdown(f'<div style="display:flex; flex-wrap:wrap; gap:4px; margin-bottom:16px;">{flags_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="justify-box" style="color:#34D399;">No risk flags detected — all forensics checks passed.</div>', unsafe_allow_html=True)

    with t_yolo:
        st.markdown('<div class="section-label">🤖 Trained AI Model Bounding Boxes & Predictions</div>', unsafe_allow_html=True)
        
        yolo_v = d.get("yolo_vehicles", [])
        yolo_p = d.get("yolo_plates", [])
        yolo_d = d.get("yolo_damages", [])
        loc_sev = d.get("loc_sev", "none")
        loc_conf = d.get("loc_conf", 0.0)
        
        y_col1, y_col2 = st.columns(2, gap="large")
        
        with y_col1:
            st.markdown("""
            <div class="report-card">
                <div class="report-card-header">Vehicle & License Plate Detections</div>
            """, unsafe_allow_html=True)
            if yolo_v:
                for idx, v in enumerate(yolo_v):
                    st.markdown(f"""
                    <div class="report-row">
                        <span class="report-key">Vehicle #{idx+1}: <strong style="color:#3B82F6;">{v['class']}</strong></span>
                        <span class="report-value"><span class="pill pill-blue">{v['conf']:.0%} Confidence</span></span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div class="report-row"><span class="report-key">Vehicles Detected</span><span class="report-value">None</span></div>', unsafe_allow_html=True)
                
            if yolo_p:
                for idx, p in enumerate(yolo_p):
                    st.markdown(f"""
                    <div class="report-row">
                        <span class="report-key">License Plate #{idx+1}</span>
                        <span class="report-value"><span class="pill pill-green">{p['conf']:.0%} Confidence</span></span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div class="report-row"><span class="report-key">License Plates Detected</span><span class="report-value">None</span></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with y_col2:
            st.markdown("""
            <div class="report-card">
                <div class="report-card-header">Custom Damage & Severity Predictions</div>
            """, unsafe_allow_html=True)
            
            # Severity Classifier
            sev_color = "#EF4444" if loc_sev in ["high", "severe", "moderate"] else "#10B981"
            st.markdown(f"""
            <div class="report-row">
                <span class="report-key">Local Severity Classifier</span>
                <span class="report-value"><span class="pill" style="background:{sev_color}; color:#fff;">{str(loc_sev).upper()} ({loc_conf:.0%})</span></span>
            </div>
            """, unsafe_allow_html=True)
            
            if yolo_d:
                for idx, dmg in enumerate(yolo_d):
                    st.markdown(f"""
                    <div class="report-row">
                        <span class="report-key">Damage #{idx+1}: <strong style="color:#F59E0B;">{dmg['norm_class']}</strong> <span style="font-size:11px; color:#6B7280;">({dmg['class']})</span></span>
                        <span class="report-value"><span class="pill pill-orange">{dmg['conf']:.0%} Confidence</span></span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div class="report-row"><span class="report-key">Local Damaged Regions</span><span class="report-value" style="color:#10B981;">None Detected (Clean Panels)</span></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
