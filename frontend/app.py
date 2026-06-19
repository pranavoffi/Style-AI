"""
StyleAI — AI Costume Generator + Hairstyle Recommender
=======================================================
Industry-grade unified Streamlit application.

Modes:
  👗  AI Costume Generator  — full 5-stage pipeline + virtual try-on
  💇  Hairstyle Recommender — standalone hairstyle analysis + generation

Navigation:
  • Landing page → choose mode
  • Hairstyle tab has "Back to Costume Generator" button
  • Costume Generator sidebar has "Switch to Hairstyle" button

Run:
    streamlit run frontend/app.py

Environment variables:
    REPLICATE_API_TOKEN=r8_xxxx
    MOCK_MODE=1   (bypass Ollama for UI testing)
"""

import os, sys, io, uuid, warnings, logging

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

MOCK_MODE = os.environ.get("MOCK_MODE", "0") == "1"

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="StyleAI — Fashion & Hair Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — Dark Luxury Theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;1,400&family=DM+Sans:wght@300;400;500;600;700&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"]  { font-family: 'DM Sans', sans-serif; }
h1, h2, h3                  { font-family: 'Playfair Display', serif; }
.stApp                      { background: #080810; color: #e4e4f0; }

/* ── Sidebar ── */
[data-testid="stSidebar"]                   { background: #0e0e1a !important; border-right: 1px solid #1e1e35; }
[data-testid="stSidebar"] [data-testid="stMarkdown"] { color: #c0c0d8; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed 0%, #5b21b6 100%);
    color: #fff; border: none; border-radius: 10px;
    font-family: 'DM Sans', sans-serif; font-weight: 600;
    transition: all .2s ease; letter-spacing: .02em;
}
.stButton > button:hover  { background: linear-gradient(135deg, #9d4edd 0%, #7c3aed 100%); transform: translateY(-1px); box-shadow: 0 4px 20px rgba(124,58,237,.4); }
.stButton > button:active { transform: translateY(0); }

/* Secondary / outline variant */
.btn-secondary > button { background: transparent !important; border: 1.5px solid #5b21b6 !important; color: #a78bfa !important; }
.btn-secondary > button:hover { background: rgba(91,33,182,.15) !important; color: #c4b5fd !important; }

/* ── Mode selector cards ── */
.mode-card {
    background: linear-gradient(145deg, #12122a, #1c1040);
    border: 1.5px solid #2e1f5e;
    border-radius: 20px; padding: 2.5rem 2rem;
    text-align: center; cursor: pointer;
    transition: all .25s ease;
}
.mode-card:hover { border-color: #7c3aed; box-shadow: 0 0 30px rgba(124,58,237,.25); transform: translateY(-4px); }
.mode-card .icon  { font-size: 4rem; margin-bottom: .75rem; }
.mode-card .title { font-family:'Playfair Display',serif; font-size:1.8rem; color:#e0d0ff; }
.mode-card .sub   { color: #8b7aaa; font-size:.92rem; margin-top:.35rem; line-height:1.5; }

/* ── Feature / info cards ── */
.feature-card {
    background: linear-gradient(135deg, #13132a 0%, #1e1040 100%);
    border: 1px solid #2e2050; border-radius: 12px;
    padding: .85rem 1.1rem; margin-bottom: .45rem;
}
.feature-label { font-size:.68rem; font-weight:700; color:#9d4edd; text-transform:uppercase; letter-spacing:.1em; }
.feature-value { font-size:.92rem; font-weight:500; color:#e0daf8; margin-top:.15rem; }

/* ── Pipeline progress bar ── */
.pipeline-step         { display:flex; align-items:center; gap:.75rem; padding:.55rem .6rem; border-radius:9px; margin:.2rem 0; }
.pipeline-step.active  { background:rgba(124,58,237,.18); border-left:3px solid #9d4edd; }
.pipeline-step.done    { background:rgba(82,183,136,.08); border-left:3px solid #52b788; }
.pipeline-step.pending { opacity:.45; }
.pipeline-step-icon    { font-size:1.1rem; min-width:1.4rem; }
.pipeline-step-label   { font-size:.84rem; font-weight:500; }

/* ── Style chips ── */
.style-chip {
    display:inline-block; background:#1e1040; color:#c4a4f0;
    padding:.3rem .9rem; border-radius:20px;
    font-size:.82rem; font-weight:600; margin:.2rem .15rem;
    border:1.5px solid #4a2a8e; transition: all .15s;
}
.style-chip-active { background:#7c3aed; color:#fff; border-color:#9d4edd; }
.style-chip:hover  { border-color:#9d4edd; color:#e0c4ff; }

/* ── Flash card ── */
.flash-card {
    background:#10101e; border:1.5px solid #222240;
    border-radius:18px; overflow:hidden; margin-bottom:1.2rem;
    transition: all .2s ease;
}
.flash-card:hover { border-color:#5a3a9e; box-shadow:0 0 25px rgba(124,58,237,.18); }
.flash-card-img   { width:100%; height:280px; object-fit:cover; display:block; }

/* ── KG match tags ── */
.match-tag { display:inline-block; padding:.25rem .7rem; border-radius:8px; font-size:.75rem; font-weight:700; margin:.2rem .15rem; }
.match-body     { background:rgba(124,58,237,.15); color:#c4a4f0; border:1px solid #5a3a8e; }
.match-skin     { background:rgba(245,158,11,.12);  color:#fbbf24; border:1px solid #92400e; }
.match-occasion { background:rgba(82,183,136,.12);  color:#6ee7b7; border:1px solid #065f46; }

/* ── Score badge ── */
.score-badge {
    display:inline-flex; align-items:center; gap:.35rem;
    background:linear-gradient(135deg,#9d4edd,#7b2cbf);
    padding:.4rem .9rem; border-radius:20px;
    font-size:.95rem; font-weight:700; color:#fff;
}

/* ── Section headers ── */
.section-header {
    font-family:'Playfair Display',serif; font-size:1.6rem;
    color:#c4a4f0; margin-bottom:.25rem;
}
.section-sub { color:#7a6a9a; font-size:.9rem; margin-bottom:1.5rem; }

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    border:2px dashed #3d2a6e !important;
    border-radius:14px !important; background:#0e0e20 !important;
    transition: border-color .2s;
}
[data-testid="stFileUploader"]:hover { border-color:#7c3aed !important; }

/* ── Progress bar ── */
.stProgress > div > div > div > div { background: linear-gradient(90deg, #7c3aed, #a855f7) !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]           { gap:1rem; background:transparent; border-bottom:1px solid #1e1e35; }
.stTabs [data-baseweb="tab"]                { background:transparent; color:#8b7aaa; font-weight:600; border-radius:8px 8px 0 0; padding:.55rem 1.2rem; }
.stTabs [aria-selected="true"]              { background:rgba(124,58,237,.15) !important; color:#c4a4f0 !important; border-bottom:2px solid #9d4edd !important; }

/* ── Inputs & selects ── */
.stTextInput input, .stSelectbox select, .stNumberInput input {
    background:#12122a !important; border:1.5px solid #2e2a4e !important;
    color:#e0d0ff !important; border-radius:10px !important;
}
.stTextInput input:focus, .stSelectbox select:focus { border-color:#7c3aed !important; }

/* ── Toasts ── */
[data-testid="stToast"] { background:#1e1040 !important; border:1px solid #5a3a8e !important; color:#e0d0ff !important; }

/* ── Chat messages ── */
[data-testid="stChatMessage"]              { background:#12122a !important; border-radius:14px !important; border:1px solid #1e1e35 !important; }
[data-testid="stChatMessageContent"]       { color:#e0daf8 !important; }

/* ── Platform badges ── */
.plat-myntra   { background:#ff3f6c; color:#fff; padding:.2rem .65rem; border-radius:8px; font-size:.72rem; font-weight:700; }
.plat-flipkart { background:#2874f0; color:#fff; padding:.2rem .65rem; border-radius:8px; font-size:.72rem; font-weight:700; }
.plat-amazon   { background:#ff9900; color:#000; padding:.2rem .65rem; border-radius:8px; font-size:.72rem; font-weight:700; }

/* ── Divider ── */
hr { border-color:#1e1e35 !important; }

/* ── Expander ── */
.streamlit-expanderHeader { background:#12122a !important; color:#c4a4f0 !important; border-radius:10px !important; }

/* ── Alert / info boxes ── */
.stAlert { background:#12122a !important; border-radius:12px !important; border:1.5px solid #2e2050 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar            { width:6px; }
::-webkit-scrollbar-track      { background:#0a0a14; }
::-webkit-scrollbar-thumb      { background:#3d2a6e; border-radius:4px; }
::-webkit-scrollbar-thumb:hover{ background:#7c3aed; }

/* ── Landing hero ── */
.hero-wrap { text-align:center; padding:3.5rem 1rem 2rem; }
.hero-badge {
    display:inline-block; background:rgba(124,58,237,.18); color:#c4a4f0;
    border:1px solid #5a3a9e; border-radius:20px;
    font-size:.78rem; font-weight:700; letter-spacing:.08em;
    padding:.3rem .9rem; text-transform:uppercase; margin-bottom:1.2rem;
}
.hero-title { font-family:'Playfair Display',serif; font-size:3.8rem; color:#f0e8ff; line-height:1.1; margin-bottom:.6rem; }
.hero-title span { color:#9d4edd; }
.hero-sub   { color:#7a6a9a; font-size:1.05rem; max-width:560px; margin:0 auto 2.5rem; line-height:1.7; }

/* ── Sidebar nav icons ── */
.sidebar-mode {
    padding:.6rem .8rem; border-radius:10px; margin:.2rem 0;
    cursor:pointer; transition:all .15s;
    border:1px solid transparent;
}
.sidebar-mode.active  { background:rgba(124,58,237,.2); border-color:#5b21b6; color:#c4a4f0; }
.sidebar-mode:hover   { background:rgba(124,58,237,.1); }

/* ── Back button special ── */
.back-btn > button {
    background:transparent !important;
    border:1.5px solid #2e2050 !important;
    color:#8b7aaa !important; font-size:.85rem !important;
}
.back-btn > button:hover { border-color:#7c3aed !important; color:#c4a4f0 !important; background:rgba(124,58,237,.08) !important; }

/* ── Try-on result frame ── */
.tryon-result-frame {
    border:2px solid #7c3aed; border-radius:16px;
    overflow:hidden; box-shadow:0 0 40px rgba(124,58,237,.3);
}

/* ── Hairstyle placeholder ── */
.hair-placeholder {
    background:linear-gradient(135deg,#12122a,#1c1040);
    border:2px dashed #3d2a6e; border-radius:16px;
    padding:3.5rem 2rem; text-align:center; color:#7c3aed;
}
</style>
""", unsafe_allow_html=True)

if MOCK_MODE:
    st.warning("🔧 MOCK MODE — Ollama calls bypassed for UI testing")

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════

def _init():
    defaults = {
        # App navigation
        "app_mode":            "landing",   # "landing" | "costume" | "hairstyle"
        # Pipeline
        "stage":               1,
        "session_id":          str(uuid.uuid4()),
        "uploaded_image":      None,
        "split_result":        None,
        "face_analysis":       None,
        "body_analysis":       None,
        "physical_profile":    None,
        "chat_engine":         None,
        "user_preferences":    None,
        "user_state":          None,
        "recommendations":     None,
        "wishlist":            [],
        "liked_items":         [],
        "behavioral_history":  [],
        "chat_entities":       {},
        "messages":            [],
        "chat_initialized":    False,
        "current_cards":       [],
        "recommendation_session": {},
        "flash_recommender":   None,
        "card_batch":          0,
        # Hairstyle
        "hs_features":         None,
        "hs_recs":             [],
        "hs_idx":              0,
        "hs_images":           {},
        "hs_analysis_done":    False,
        # Shared try-on instance
        "sd_tryon_instance":   None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "_bootstrapped" not in st.session_state:
        st.session_state._bootstrapped = True
        sid = st.session_state.session_id
        try:
            from backend.db.session_store import create_session
            create_session(sid)
        except Exception:
            pass
        st.query_params["session"] = sid


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_splitter():
    from backend.cv.image_splitter import ImageSplitter
    return ImageSplitter()


def _pil_to_bytes(img, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _bytes_to_pil(b):
    from PIL import Image
    return Image.open(io.BytesIO(b)).convert("RGB")


def _crop_face(image_bytes: bytes) -> bytes:
    """MediaPipe face crop with generous padding for hairstyle VLM."""
    try:
        import cv2, mediapipe as mp, numpy as np
        mp_fd = mp.solutions.face_detection
        arr   = np.frombuffer(image_bytes, np.uint8)
        img   = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return image_bytes
        h, w, _ = img.shape
        with mp_fd.FaceDetection(min_detection_confidence=0.5) as fd:
            res = fd.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.detections:
                b  = res.detections[0].location_data.relative_bounding_box
                x1 = max(0, int(b.xmin * w) - int(b.width * w * .35))
                y1 = max(0, int(b.ymin * h) - int(b.height * h * .55))
                x2 = min(w, int((b.xmin + b.width)  * w) + int(b.width  * w * .35))
                y2 = min(h, int((b.ymin + b.height) * h) + int(b.height * h * .30))
                face = img[y1:y2, x1:x2]
                _, buf = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 92])
                return buf.tobytes()
    except Exception:
        pass
    return image_bytes


def _compress_image(image_bytes: bytes, size: int = 768) -> bytes:
    from PIL import Image as PILImage, ImageOps
    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((size, size), PILImage.LANCZOS)
    img = ImageOps.pad(img, (size, size), color=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _service_status():
    ollama_ok = False
    try:
        import requests as _r
        ollama_ok = _r.get("http://localhost:11434/api/tags", timeout=2).status_code == 200
    except Exception:
        pass
    replicate_ok = bool(os.getenv("REPLICATE_API_TOKEN"))
    return ollama_ok, replicate_ok


def _feature_grid(features: dict):
    icons = {
        "Gender": "🧍", "Face shape": "🔷", "Skin tone": "🎨",
        "Hair": "💈", "Eyebrows": "〰️", "Eyes": "👁️",
        "Nose": "👃", "Lips": "💋", "Beard": "🧔",
        "Head pose": "📐", "Distinct features": "✨",
    }
    cols = st.columns(2)
    for i, (k, v) in enumerate(features.items()):
        with cols[i % 2]:
            st.markdown(
                f'<div class="feature-card">'
                f'<div class="feature-label">{icons.get(k,"•")} {k}</div>'
                f'<div class="feature-value">{v}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _stage_progress(current: int):
    steps = [
        (1, "📸", "Upload Photo"),
        (2, "🔬", "Analyze Features"),
        (3, "💬", "Chat Preferences"),
        (4, "🧠", "Build Profile"),
        (5, "✨", "Recommendations"),
    ]
    for num, icon, label in steps:
        if num < current:
            cls = "done";    ico = "✅"
        elif num == current:
            cls = "active";  ico = icon
        else:
            cls = "pending"; ico = icon
        st.markdown(
            f'<div class="pipeline-step {cls}">'
            f'<span class="pipeline-step-icon">{ico}</span>'
            f'<span class="pipeline-step-label">{label}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        # Brand
        st.markdown(
            '<div style="padding:.8rem 0 1.2rem;">'
            '<span style="font-family:\'Playfair Display\',serif;font-size:1.5rem;color:#c4a4f0;">✨ StyleAI</span>'
            '<div style="font-size:.72rem;color:#5a4a7a;margin-top:.1rem;letter-spacing:.12em;text-transform:uppercase;">Fashion & Hair Studio</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        mode = st.session_state.app_mode

        # Mode switcher
        st.markdown('<div style="font-size:.72rem;font-weight:700;color:#5a4a7a;letter-spacing:.1em;text-transform:uppercase;margin-bottom:.4rem;">MODE</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("👗 Costume", use_container_width=True,
                         type="primary" if mode == "costume" else "secondary",
                         key="sb_costume"):
                st.session_state.app_mode = "costume"
                st.rerun()
        with col2:
            if st.button("💇 Hair", use_container_width=True,
                         type="primary" if mode == "hairstyle" else "secondary",
                         key="sb_hair"):
                st.session_state.app_mode = "hairstyle"
                st.rerun()

        st.divider()

        # Pipeline progress (costume mode)
        if mode == "costume":
            st.markdown('<div style="font-size:.72rem;font-weight:700;color:#5a4a7a;letter-spacing:.1em;text-transform:uppercase;margin-bottom:.6rem;">PIPELINE</div>', unsafe_allow_html=True)
            _stage_progress(st.session_state.stage)

            if st.session_state.physical_profile:
                st.divider()
                p = st.session_state.physical_profile
                st.markdown('<div style="font-size:.72rem;font-weight:700;color:#5a4a7a;letter-spacing:.1em;text-transform:uppercase;margin-bottom:.4rem;">YOUR PROFILE</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="feature-card" style="margin-bottom:.35rem;">
                    <div class="feature-label">🔷 Face Shape</div>
                    <div class="feature-value">{getattr(p,'face_shape','—')}</div>
                </div>
                <div class="feature-card" style="margin-bottom:.35rem;">
                    <div class="feature-label">🧍 Body Type</div>
                    <div class="feature-value">{getattr(p,'body_type','—')}</div>
                </div>
                <div class="feature-card" style="margin-bottom:.35rem;">
                    <div class="feature-label">🎨 Skin Tone</div>
                    <div class="feature-value">{getattr(p,'skin_tone','—')}</div>
                </div>
                """, unsafe_allow_html=True)

            if st.session_state.wishlist:
                st.divider()
                st.markdown(f'<div style="color:#a78bfa;font-size:.88rem;">⭐ Wishlist: <b>{len(st.session_state.wishlist)}</b> items</div>', unsafe_allow_html=True)

        st.divider()

        # Service status
        ollama_ok, replicate_ok = _service_status()
        st.markdown('<div style="font-size:.72rem;font-weight:700;color:#5a4a7a;letter-spacing:.1em;text-transform:uppercase;margin-bottom:.5rem;">SERVICES</div>', unsafe_allow_html=True)
        st.markdown(f"{'🟢' if ollama_ok else '🔴'} Ollama {'Running' if ollama_ok else 'Not running'}")
        st.markdown(f"{'🟢' if replicate_ok else '🔴'} Replicate {'Connected' if replicate_ok else 'Token not set'}")

        with st.expander("🔑 API Token Setup"):
            st.code(
                "# Linux / macOS\nexport REPLICATE_API_TOKEN=r8_xxxx\n\n"
                "# Windows PowerShell\n$env:REPLICATE_API_TOKEN='r8_xxxx'",
                language="bash",
            )

        with st.expander("🛠 Ollama Setup"):
            st.code(
                "curl -fsSL https://ollama.com/install.sh | sh\n"
                "ollama pull llava:7b\nollama pull gemma3\nollama serve",
                language="bash",
            )

        st.divider()
        st.caption(f"Session: `{st.session_state.session_id[:8]}…`")
        st.caption("💡 Replicate charges ~$0.04–0.08/image")


# ══════════════════════════════════════════════════════════════════════════════
# LANDING PAGE
# ══════════════════════════════════════════════════════════════════════════════

def render_landing():
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">✨ AI-Powered Fashion Studio</div>
        <div class="hero-title">Your Personal <span>Style AI</span></div>
        <p class="hero-sub">
            Upload your photo and let our AI analyse your face & body, 
            recommend outfits tailored to you, and virtually try them on —
            or discover your perfect hairstyle in seconds.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, spacer, col2 = st.columns([1, .08, 1])

    with col1:
        st.markdown("""
        <div class="mode-card">
            <div class="icon">👗</div>
            <div class="title">AI Costume Generator</div>
            <div class="sub">
                Full 5-stage pipeline: analyse your body &amp; face, 
                chat your preferences, get KG-ranked outfit recommendations,
                and virtually try on the top pick with AI.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🚀 Launch Costume Studio", use_container_width=True, key="land_costume", type="primary"):
            st.session_state.app_mode = "costume"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="mode-card">
            <div class="icon">💇</div>
            <div class="title">AI Hairstyle Recommender</div>
            <div class="sub">
                Upload a portrait, let LLaVA analyse your facial features,
                receive ranked hairstyle recommendations, and generate
                your new look with Replicate Flux Pro.
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🚀 Launch Hair Studio", use_container_width=True, key="land_hair", type="primary"):
            st.session_state.app_mode = "hairstyle"
            st.rerun()

    # Feature strip
    st.markdown("<br>", unsafe_allow_html=True)
    fc1, fc2, fc3, fc4 = st.columns(4)
    for col, icon, label, desc in [
        (fc1, "🧠", "VLM Analysis",     "LLaVA + Gemma3 analyse face & body"),
        (fc2, "🕸️", "Knowledge Graph",  "RGCN-scored fashion recommendations"),
        (fc3, "🎨", "Flux Pro Try-On",  "Replicate flux-2-pro image generation"),
        (fc4, "💾", "Session Memory",   "Wishlist & liked items persist"),
    ]:
        with col:
            st.markdown(f"""
            <div style="background:#0f0f22;border:1px solid #1e1e35;border-radius:14px;padding:1.2rem 1rem;text-align:center;">
                <div style="font-size:2rem;margin-bottom:.5rem;">{icon}</div>
                <div style="font-family:'Playfair Display',serif;font-size:1rem;color:#c4a4f0;margin-bottom:.3rem;">{label}</div>
                <div style="font-size:.78rem;color:#6a5a8a;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HAIRSTYLE RECOMMENDER (standalone mode)
# ══════════════════════════════════════════════════════════════════════════════

def render_hairstyle_standalone():
    # Header + back button
    hcol, bcol = st.columns([3, 1])
    with hcol:
        st.markdown('<div class="section-header">💇 AI Hairstyle Recommender</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Upload a portrait · AI analyses your face · Get personalised hairstyle recommendations</div>', unsafe_allow_html=True)
    with bcol:
        st.markdown('<div class="back-btn">', unsafe_allow_html=True)
        if st.button("← Back to Costume Studio", use_container_width=True, key="hair_back"):
            st.session_state.app_mode = "costume"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()

    def _reset_hs():
        st.session_state.hs_features      = None
        st.session_state.hs_recs          = []
        st.session_state.hs_idx           = 0
        st.session_state.hs_images        = {}
        st.session_state.hs_analysis_done = False

    left_col, right_col = st.columns([1, 1.35], gap="large")

    # ── LEFT: Upload + Features ─────────────────────────────────────────────
    with left_col:
        st.markdown("#### 📸 Your Photo")
        uploaded = st.file_uploader(
            "Upload a clear front-facing portrait",
            type=["jpg", "jpeg", "png", "webp"],
            help="Best results: good lighting, clear face view.",
            on_change=_reset_hs,
            key="hs_uploader",
        )

        if uploaded:
            img_bytes = uploaded.read()
            # Persist across reruns
            if "hs_original_bytes" not in st.session_state or st.session_state.get("hs_last_upload") != uploaded.name:
                st.session_state.hs_original_bytes = img_bytes
                st.session_state.hs_last_upload    = uploaded.name

            st.image(img_bytes, caption="Original photo", use_container_width=True)

            # ── Analyse button ─────────────────────────────────────────────
            if not st.session_state.hs_analysis_done:
                if st.button("🔍 Analyse My Face", type="primary", use_container_width=True, key="hs_analyse_btn"):
                    with st.status("Analysing your facial features…", expanded=True) as status:
                        # Face detect / crop
                        st.write("⬛ Detecting & cropping face…")
                        try:
                            from hairstyle.face_validator import validate_face  # type: ignore
                            if not validate_face(img_bytes):
                                st.error("❌ No face detected. Please upload a clear portrait.")
                                st.stop()
                        except Exception:
                            pass  # fallback — skip validation if module unavailable
                        cropped   = _crop_face(img_bytes)
                        processed = _compress_image(cropped)
                        st.write("✅ Face prepared")

                        # VLM
                        st.write("⬛ Running VLM facial analysis (LLaVA)…")
                        try:
                            from backend.hairstyle.vlm_client import call_hairstyle_vlm
                            raw = call_hairstyle_vlm(processed)
                        except ConnectionError as e:
                            st.error(f"🔌 Ollama connection failed:\n\n{e}")
                            st.stop()
                        except TimeoutError as e:
                            st.error(f"⏱️ {e}")
                            st.stop()
                        except Exception as e:
                            st.error(f"❌ VLM error: {e}")
                            st.stop()

                        if not raw:
                            st.error("❌ VLM returned empty response. Try again.")
                            st.stop()
                        st.write("✅ Facial analysis complete")

                        # Parse + recommend
                        st.write("⬛ Parsing features & building recommendations…")
                        from backend.hairstyle.parser import parse_hairstyle_vlm_output
                        from backend.hairstyle.recommender import recommend_hairstyles
                        features = parse_hairstyle_vlm_output(raw)
                        recs     = recommend_hairstyles(features)
                        st.session_state.hs_features      = features
                        st.session_state.hs_recs          = recs
                        st.session_state.hs_idx           = 0
                        st.session_state.hs_images        = {}
                        st.session_state.hs_analysis_done = True
                        st.write(f"✅ {len(recs)} hairstyles recommended")
                        status.update(label="✅ Analysis complete!", state="complete")
                    st.rerun()

            # ── Features display ───────────────────────────────────────────
            if st.session_state.hs_analysis_done and st.session_state.hs_features:
                st.markdown("#### 🧬 Detected Facial Features")
                _feature_grid(st.session_state.hs_features)
                with st.expander("📋 Raw JSON"):
                    st.json(st.session_state.hs_features)
                if st.button("🔄 Re-analyse", key="hs_reanalyse"):
                    _reset_hs()
                    st.rerun()

        else:
            # Welcome placeholder
            st.markdown("""
            <div style="background:linear-gradient(135deg,#12122a,#1c1040);
                        border:2px dashed #2e1f5e;border-radius:16px;
                        padding:2.5rem;text-align:center;color:#9d4edd;margin-top:1.5rem;">
                <div style="font-size:3.5rem;margin-bottom:.75rem;">💇</div>
                <div style="font-family:'Playfair Display',serif;font-size:1.3rem;color:#c4a4f0;">Discover Your Perfect Hairstyle</div>
                <p style="color:#6d28d9;font-size:.88rem;margin-top:.5rem;line-height:1.6;">
                    Upload a clear portrait photo to begin.<br>
                    Our AI will analyse your face shape and recommend<br>hairstyles perfectly suited to you.
                </p>
                <div style="margin-top:1.2rem;font-size:.78rem;color:#7c3aed;">
                    ✓ All genders &nbsp;·&nbsp; ✓ All face shapes &nbsp;·&nbsp; ✓ All hair types
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── RIGHT: Recommendations + Generated ──────────────────────────────────
    with right_col:
        if not st.session_state.hs_analysis_done or not st.session_state.hs_recs:
            st.markdown('<div class="hair-placeholder"><div style="font-size:3.5rem;">💇</div><div style="font-weight:600;margin-top:.75rem;font-size:1.1rem;">Your new hairstyle preview</div><div style="font-size:.85rem;color:#5a3a9e;margin-top:.35rem;">Analyse your photo to see recommendations</div></div>', unsafe_allow_html=True)
            return

        from backend.hairstyle.recommender import HairstyleRecommendation
        recs: list = st.session_state.hs_recs
        idx        = st.session_state.hs_idx
        cur        = recs[idx]

        st.markdown("#### 💈 Recommended Hairstyles")

        # Chips
        chips = ""
        for i, r in enumerate(recs):
            act = "style-chip-active" if i == idx else ""
            chips += f'<span class="style-chip {act}">#{i+1} {r.name}</span> '
        st.markdown(chips, unsafe_allow_html=True)
        st.markdown("")
        st.info(f"**{cur.name}** — {cur.reason}")

        gen_col, nav_col = st.columns([2, 1])
        style_key = cur.name
        already   = style_key in st.session_state.hs_images

        with gen_col:
            btn_lbl = f"✨ {'Regenerate' if already else 'Generate'} '{cur.name}'"
            if st.button(btn_lbl, type="primary", use_container_width=True, key=f"hs_gen_{idx}"):
                with st.spinner(f"Generating **{cur.name}** hairstyle via Replicate…"):
                    try:
                        from backend.hairstyle.replicate_generator import generate_hairstyle_image
                        orig_bytes = st.session_state.get("hs_original_bytes") or (uploaded.read() if uploaded else None)
                        if not orig_bytes:
                            st.error("⚠️ No image found. Please re-upload.")
                            st.stop()
                        orig_pil = _bytes_to_pil(orig_bytes)
                        result   = generate_hairstyle_image(orig_pil, cur.prompt_style, st.session_state.hs_features)
                        st.session_state.hs_images[style_key] = result
                        st.rerun()
                    except EnvironmentError as e:
                        st.error(f"🔑 API Token Error:\n\n{e}")
                    except Exception as e:
                        st.error(f"❌ Generation failed: {e}")

        with nav_col:
            if len(recs) > 1:
                nxt = (idx + 1) % len(recs)
                if st.button(f"→ Try #{nxt+1}", use_container_width=True, key=f"hs_nav_{idx}"):
                    st.session_state.hs_idx = nxt
                    st.rerun()

        st.markdown("")

        if style_key in st.session_state.hs_images:
            result_img = st.session_state.hs_images[style_key]
            orig_bytes = st.session_state.get("hs_original_bytes")

            c1, c2 = st.columns(2)
            with c1:
                st.image(orig_bytes or [], caption="Original", use_container_width=True)
            with c2:
                st.markdown('<div class="tryon-result-frame">', unsafe_allow_html=True)
                st.image(result_img, caption=f"✨ {cur.name}", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.download_button(
                "⬇️ Download Result",
                data=_pil_to_bytes(result_img),
                file_name=f"hairstyle_{cur.name.lower().replace(' ','_')}.png",
                mime="image/png",
                use_container_width=True,
            )
            cached = [k for k in st.session_state.hs_images if k != style_key]
            if cached:
                st.caption(f"💾 Also generated: {', '.join(cached)} — click chips above to switch without re-generating.")
        else:
            st.markdown('<div class="hair-placeholder"><div style="font-size:3rem;">✨</div><div style="font-weight:600;margin-top:.5rem;">Click Generate to create your look</div><div style="font-size:.82rem;color:#5a3a9e;margin-top:.3rem;">Your new hairstyle will appear here</div></div>', unsafe_allow_html=True)

    # ── Auto-generate top recommendation ───────────────────────────────────
    if (
        st.session_state.hs_analysis_done
        and st.session_state.hs_recs
        and not st.session_state.hs_images
        and st.session_state.get("hs_auto_gen_triggered") != st.session_state.hs_recs[0].name
    ):
        top = st.session_state.hs_recs[0]
        if st.session_state.get("hs_original_bytes"):
            st.session_state.hs_auto_gen_triggered = top.name
            with st.spinner(f"⚡ Auto-generating top recommendation: **{top.name}**…"):
                try:
                    from backend.hairstyle.replicate_generator import generate_hairstyle_image
                    orig_pil = _bytes_to_pil(st.session_state.hs_original_bytes)
                    result   = generate_hairstyle_image(orig_pil, top.prompt_style, st.session_state.hs_features)
                    st.session_state.hs_images[top.name] = result
                    st.rerun()
                except Exception:
                    pass  # silently skip — user can manually generate


# ══════════════════════════════════════════════════════════════════════════════
# COSTUME GENERATOR — Stage Functions
# ══════════════════════════════════════════════════════════════════════════════

def _header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def stage_1_upload():
    _header("📸 Upload Your Photo", "A full-body photo gives the best personalization results.")

    st.markdown("""
    <div style="background:linear-gradient(135deg,#12122a,#1c1040);border:1.5px solid #1e1e35;
                border-radius:16px;padding:1.2rem 1.5rem;margin-bottom:1.5rem;">
        <div style="display:flex;gap:1.5rem;flex-wrap:wrap;">
            <div><span style="color:#9d4edd;font-weight:700;">✓</span> <span style="color:#b0a0d0;font-size:.88rem;">Full-body photo</span></div>
            <div><span style="color:#9d4edd;font-weight:700;">✓</span> <span style="color:#b0a0d0;font-size:.88rem;">Good lighting</span></div>
            <div><span style="color:#9d4edd;font-weight:700;">✓</span> <span style="color:#b0a0d0;font-size:.88rem;">Neutral background</span></div>
            <div><span style="color:#9d4edd;font-weight:700;">✓</span> <span style="color:#b0a0d0;font-size:.88rem;">Face clearly visible</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_upload, col_preview = st.columns([1.2, 1])

    with col_upload:
        uploaded = st.file_uploader(
            "Choose your photo",
            type=["jpg", "jpeg", "png"],
            help="JPG/PNG up to 200 MB",
        )

        if uploaded:
            img_bytes = uploaded.read()
            st.session_state.uploaded_image = img_bytes

            if st.button("🔍 Analyze Image & Continue", type="primary", use_container_width=True):
                with st.spinner("Analyzing image with YOLO…"):
                    try:
                        splitter = _get_splitter()
                        result   = splitter.split(img_bytes)
                        st.session_state.split_result = result
                        if result.success:
                            st.session_state.stage = 2
                            st.rerun()
                        else:
                            st.error(f"❌ Analysis failed: {result.error}")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    with col_preview:
        if st.session_state.uploaded_image:
            st.image(st.session_state.uploaded_image, caption="Your photo", use_container_width=True)
        else:
            st.markdown("""
            <div style="background:#0e0e20;border:2px dashed #2e1f5e;border-radius:14px;
                        padding:3rem 2rem;text-align:center;color:#5a3a8e;height:100%;
                        display:flex;flex-direction:column;align-items:center;justify-content:center;">
                <div style="font-size:3rem;margin-bottom:1rem;">📸</div>
                <div style="font-size:.9rem;color:#4a3a7e;">Your photo will appear here</div>
            </div>
            """, unsafe_allow_html=True)


def stage_2_analyze():
    _header("🔬 Analyzing Your Features", "LLaVA & Gemma3 analyse your face and body in detail.")

    result = st.session_state.split_result

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div style="font-size:.75rem;font-weight:700;color:#9d4edd;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem;">👤 FACE CROP</div>', unsafe_allow_html=True)
        if result and result.face_crop:
            st.image(result.face_crop, use_container_width=True)
        else:
            st.info("No face region detected")
    with c2:
        st.markdown('<div style="font-size:.75rem;font-weight:700;color:#9d4edd;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem;">🧍 BODY CROP</div>', unsafe_allow_html=True)
        if result and result.body_crop:
            st.image(result.body_crop, use_container_width=True)
        else:
            st.info("No body region detected")

    if result and result.warnings:
        for w in result.warnings:
            st.warning(f"⚠️ {w}")

    st.markdown("")
    if st.button("🧠 Run Full Analysis", type="primary", use_container_width=True):
        progress = st.progress(0, text="Starting analysis…")
        try:
            from backend.vlm.face_analyzer import FaceAnalyzer
            from backend.vlm.body_analyzer import BodyAnalyzer
            from backend.vlm.physical_profile import PhysicalProfileBuilder

            progress.progress(15, "Analysing face with LLaVA…")
            if result and result.face_crop:
                st.session_state.face_analysis = FaceAnalyzer().analyze(result.face_crop)
            progress.progress(45, "Analysing body with Gemma3…")
            if result and result.body_crop:
                st.session_state.body_analysis = BodyAnalyzer().analyze(result.body_crop)

            if st.session_state.face_analysis and st.session_state.body_analysis:
                progress.progress(75, "Building physical profile…")
                profile = PhysicalProfileBuilder().build(
                    st.session_state.face_analysis,
                    st.session_state.body_analysis,
                    st.session_state.session_id,
                )
                st.session_state.physical_profile = profile
                try:
                    from backend.db.session_store import save_physical_profile
                    save_physical_profile(st.session_state.session_id, profile.to_dict())
                except Exception:
                    pass
                progress.progress(100, "Done!")
                st.session_state.stage = 3
                st.rerun()
            else:
                st.error("Could not complete face/body analysis.")
        except Exception as e:
            st.error(f"❌ Error: {e}")
            logger.exception("Stage 2 error")

    col_back, _ = st.columns([1, 3])
    with col_back:
        if st.button("← Back to Upload"):
            st.session_state.stage = 1
            st.rerun()


def stage_3_chat():
    _header("💬 Tell Us Your Style", "Chat with our AI to discover your ideal outfit preferences.")

    if st.session_state.get("chat_engine") is None and st.session_state.physical_profile:
        from backend.llm.chat_engine import ChatEngine
        st.session_state.chat_engine = ChatEngine(
            st.session_state.physical_profile, st.session_state.session_id
        )

    engine = st.session_state.chat_engine

    if not st.session_state.chat_initialized:
        try:
            opening = engine.get_opening_message() if engine else None
        except Exception:
            opening = None
        if not opening or not isinstance(opening, str):
            opening = (
                "Hi! 👋 Welcome to your personal style session.\n\n"
                "What occasion are you dressing for today?\n\n"
                "👗 **Wedding** | 💼 **Office** | 🎉 **Party** | ☕ **Casual** | 🪔 **Festive** | 💕 **Date**"
            )
        st.session_state.messages = [{"role": "assistant", "content": opening}]
        st.session_state.chat_initialized = True

    # Chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if not isinstance(msg, dict):
                continue
            with st.chat_message(msg.get("role", "assistant")):
                st.markdown(msg.get("content", ""))

    user_input = st.chat_input("Type your message…")
    if user_input and user_input.strip():
        st.session_state.messages.append({"role": "user", "content": user_input.strip()})
        try:
            response = engine.process_message(user_input.strip()) if engine else None
        except Exception as e:
            logger.error(f"ChatEngine error: {e}")
            response = None
        if not response or not isinstance(response, str):
            response = "What occasion are you dressing for? (Wedding / Office / Party / Casual)"
        st.session_state.messages.append({"role": "assistant", "content": response})
        try:
            st.session_state.chat_entities = engine.get_entities()
        except Exception:
            pass
        st.rerun()

    # Ready check
    is_ready = False
    try:
        is_ready = engine.is_complete() if engine else False
    except Exception:
        pass

    if is_ready:
        st.success("✅ Great! I have everything I need. Ready to find your perfect outfits?")
        if st.button("🎯 Show My Recommendations", type="primary"):
            prefs = engine.get_user_preferences()
            st.session_state.user_preferences = prefs
            st.session_state.chat_entities = {
                "occasion": prefs.occasion,
                "style": prefs.style,
                "budget_range": prefs.budget_range,
                "preferred_colors": prefs.preferred_colors,
                "brand_preference": prefs.brand_preference,
                "ready_to_recommend": True,
            }
            st.session_state.stage = 4
            st.rerun()

    # Manual skip
    st.markdown("---")
    with st.expander("⚡ Skip chat — set preferences manually"):
        mc1, mc2 = st.columns(2)
        with mc1:
            s_occ    = st.selectbox("Occasion", ["wedding","office","party","casual","festive","date","beach","college"])
            s_budget = st.number_input("Budget (₹)", min_value=500, max_value=50000, value=3000, step=500)
            s_style  = st.selectbox("Style", ["ethnic","western","fusion","formal","casual","sporty"])
        with mc2:
            s_colors = st.multiselect("Preferred Colors",
                ["Red","Blue","Pink","Black","White","Gold","Green","Navy","Coral","Purple","Ivory","Maroon"])
            s_brand  = st.selectbox("Brand Preference", ["No preference","Myntra","Flipkart","Amazon"])
        if st.button("✅ Use These & Get Recommendations", type="primary"):
            from backend.llm.chat_engine import UserPreference
            br = ("under_500" if s_budget < 500 else "500_2000" if s_budget < 2000
                  else "2000_5000" if s_budget < 5000 else "5000_plus")
            st.session_state.user_preferences = UserPreference(
                occasion=s_occ, style=s_style, budget_range=br,
                preferred_colors=[c.lower() for c in s_colors],
                brand_preference=s_brand,
                session_id=st.session_state.session_id,
            )
            st.session_state.stage = 4
            st.rerun()

    col_back, _ = st.columns([1, 3])
    with col_back:
        if st.button("← Back"):
            st.session_state.stage = 2
            st.session_state.chat_initialized = False
            st.session_state.messages = []
            st.rerun()


def stage_4_build():
    _header("🧠 Building Your Fashion Profile", "Fusing physical + preference signals into your style vector.")
    with st.spinner("Encoding your style vector with MLP + KG…"):
        try:
            from backend.fusion.user_state_builder import UserStateBuilder
            state = UserStateBuilder().build_state(
                physical_profile   = st.session_state.physical_profile,
                user_preferences   = st.session_state.user_preferences,
                session_id         = st.session_state.session_id,
                behavioral_history = st.session_state.behavioral_history,
            )
            st.session_state.user_state = state
            try:
                from backend.db.session_store import save_user_state
                save_user_state(st.session_state.session_id, state.to_dict())
            except Exception:
                pass
            st.session_state.stage = 5
            st.rerun()
        except Exception as e:
            st.error(f"❌ Error building user state: {e}")


def _get_recommendations():
    from backend.kg.fashion_kg import FashionKG
    from backend.kg.rgcn import KGScorer, PhysicalProfile as RP, ConversationEntities as CE
    from backend.recommender.flash_card import FlashCardRecommender

    profile = st.session_state.physical_profile
    prefs   = st.session_state.user_preferences

    kg = FashionKG()
    if not kg.load_crawled_data():
        try: kg.load_seed_data("data/kg_seed/")
        except Exception: pass
    try:
        kg.load_from_graph_dataset()
        kg.build_edges()
    except Exception: pass

    scorer      = KGScorer(kg)
    recommender = FlashCardRecommender(kg, scorer)
    st.session_state.flash_recommender = recommender

    budget_map = {"under_500": 500, "500_2000": 2000, "2000_5000": 5000, "5000_plus": 100000}
    budget_max = budget_map.get(prefs.budget_range, 2000)

    rp = RP(body_type=profile.body_type, skin_tone=profile.skin_tone, face_shape=profile.face_shape)
    ce = CE(
        occasion=prefs.occasion, budget=budget_max,
        budget_range=prefs.budget_range,
        style_preferences=[prefs.style] if prefs.style else [],
        preferred_colors=prefs.preferred_colors or [],
    )
    result = recommender.get_recommendations(
        user_state=st.session_state.user_state,
        physical_profile=rp, conversation_entities=ce,
        n=3, session_id=st.session_state.session_id,
    )
    st.session_state.current_cards = result.cards
    return result


def _render_tryon_for_card(card):
    """Render the virtual try-on section for a single flash card.
    ONLY auto-generates the #1 (top) recommended costume.
    """
    from io import BytesIO as _BytesIO
    from PIL import Image as _Image

    result_key = f"tryon_result_{card.product_id}"
    auto_key   = f"tryon_auto_{card.product_id}"

    # ── If result already exists, show it ─────────────────────────────────
    if result_key in st.session_state:
        prev_bytes, prev_prompt = st.session_state[result_key]
        prev_img = _Image.open(_BytesIO(prev_bytes))

        st.success("✅ Virtual Try-On ready!")
        img_col, info_col = st.columns([2, 1])
        with img_col:
            st.markdown('<div class="tryon-result-frame">', unsafe_allow_html=True)
            st.image(prev_img, caption=f"Try-On: {card.name}", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with info_col:
            st.markdown("**AI Generation Details**")
            if prev_prompt.hairstyle:
                st.caption("💇 Hairstyle")
                st.write(f"• {prev_prompt.hairstyle[:70]}")
            if prev_prompt.stage6_product:
                st.caption("👗 Outfit")
                for v in list(prev_prompt.stage6_product.values())[:3]:
                    st.write(f"• {str(v)[:50]}")
            if prev_prompt.stage3_chat:
                st.caption("🎭 Occasion")
                for v in list(prev_prompt.stage3_chat.values())[:2]:
                    st.write(f"• {str(v)[:50]}")

        # Download
        buf = _BytesIO()
        prev_img.save(buf, format="PNG")
        st.download_button(
            "⬇️ Download Try-On Image", buf.getvalue(),
            file_name=f"tryon_{card.product_id}.png", mime="image/png",
            key=f"tryon_dl_{card.product_id}",
        )
        if st.button("🔄 Regenerate", key=f"tryon_regen_{card.product_id}"):
            del st.session_state[result_key]
            if auto_key in st.session_state:
                del st.session_state[auto_key]
            st.rerun()
        return

    # ── Preview panel ──────────────────────────────────────────────────────
    chat_entities    = st.session_state.get("chat_entities", {}) or {}
    physical_profile = st.session_state.get("physical_profile")
    face_analysis    = st.session_state.get("face_analysis")

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.caption("👗 **Outfit**")
        st.write(f"**{card.name}**")
        st.write(f"Brand: {card.brand}")
        st.write(f"Category: {card.category}")
    with col_b:
        st.caption("🎭 **Occasion**")
        st.write(f"Occasion: {chat_entities.get('occasion','—')}")
        st.write(f"Style: {chat_entities.get('style','—')}")
        colors = chat_entities.get("preferred_colors", [])
        st.write(f"Colors: {', '.join(colors) if colors else '—'}")
    with col_c:
        st.caption("💇 **Face + Hair**")
        if face_analysis:
            from backend.sd.tryon import FACE_SHAPE_HAIRSTYLE
            face_shape = getattr(face_analysis, "face_shape", "—") or "—"
            gender     = getattr(face_analysis, "gender", "female") or "female"
            skin_tone  = getattr(face_analysis, "skin_tone", "—") or "—"
            gkey       = "female" if "female" in gender.lower() else "male"
            hs_preview = FACE_SHAPE_HAIRSTYLE.get(face_shape.lower(), {}).get(gkey, "Natural style")
            st.write(f"Face: {face_shape}")
            st.write(f"Skin: {skin_tone}")
            st.caption(f"*Hair: {hs_preview[:50]}*")
        else:
            st.write("Upload photo first")
    with col_d:
        st.caption("👟 **Footwear & Accessories**")
        from backend.sd.tryon import CATEGORY_FULL_OUTFIT
        outfit = CATEGORY_FULL_OUTFIT.get((card.category or "").lower(), {})
        st.write(f"👟 {outfit.get('footwear','—')[:45]}")
        st.write(f"💍 {outfit.get('accessory','—')[:45]}")

    st.markdown("---")

    # Strength slider
    strength = st.slider(
        "Outfit Transformation Intensity",
        min_value=0.35, max_value=0.70, value=0.60, step=0.05,
        key=f"tryon_strength_{card.product_id}",
        help="0.35 = subtle change · 0.55 = balanced · 0.70 = strong transformation",
    )

    if not st.session_state.get("uploaded_image"):
        st.warning("⚠️ Upload your photo in Stage 1 first.")
        return

    # Generate button
    with st.form(key=f"tryon_form_{card.product_id}"):
        submitted = st.form_submit_button(
            "✨ Generate Virtual Try-On", type="primary", use_container_width=True
        )

    if submitted:
        ph = st.empty()
        ph.info("🎨 Generating your try-on image via Replicate flux-2-pro… (~30 sec)")
        try:
            if "sd_tryon_instance" not in st.session_state or st.session_state.sd_tryon_instance is None:
                from backend.sd.tryon import SDTryOn
                st.session_state.sd_tryon_instance = SDTryOn()

            tryon = st.session_state.sd_tryon_instance
            result_img, prompt = tryon.generate_from_session(
                session_state=st.session_state, flash_card=card, strength=strength
            )
            ph.empty()
            buf = _BytesIO()
            result_img.save(buf, format="PNG")
            st.session_state[result_key] = (buf.getvalue(), prompt)
            st.session_state[auto_key]   = True
            st.rerun()
        except Exception as e:
            ph.empty()
            st.error(f"❌ Try-On failed: {e}")
            logger.exception(f"Try-On error: {e}")

    # ── Auto-generate ONLY the #1 (top) card ─────────────────────────────
    top_cards = st.session_state.get("current_cards", [])
    is_top    = bool(top_cards and top_cards[0].product_id == card.product_id)
    if (
        is_top
        and not st.session_state.get(auto_key)
        and st.session_state.get("uploaded_image")
    ):
        st.session_state[auto_key] = True
        ph2 = st.empty()
        ph2.info("⚡ Auto-generating try-on for the **#1 recommended outfit**…")
        try:
            if "sd_tryon_instance" not in st.session_state or st.session_state.sd_tryon_instance is None:
                from backend.sd.tryon import SDTryOn
                st.session_state.sd_tryon_instance = SDTryOn()
            tryon = st.session_state.sd_tryon_instance
            result_img, prompt = tryon.generate_from_session(
                session_state=st.session_state, flash_card=card, strength=0.60
            )
            ph2.empty()
            from io import BytesIO as _BIO
            buf = _BIO()
            result_img.save(buf, format="PNG")
            st.session_state[result_key] = (buf.getvalue(), prompt)
            st.rerun()
        except Exception as e:
            ph2.empty()
            logger.warning(f"Auto try-on failed: {e}")


def _render_flash_card_custom(card, idx: int):
    """Render a single flash card with custom dark-luxury styling."""
    from backend.recommender.flash_card import PLATFORM_COLORS, PLATFORM_BADGES

    plat_color = PLATFORM_COLORS.get(card.platform, "#555")
    plat_badge = PLATFORM_BADGES.get(card.platform, card.platform)
    score_pct  = round(getattr(card, "kg_score", 0) * 100)

    st.markdown('<div class="flash-card">', unsafe_allow_html=True)

    # Image
    if getattr(card, "image_url", ""):
        st.markdown(
            f'<img class="flash-card-img" src="{card.image_url}" '
            f'onerror="this.src=\'data:image/svg+xml,<svg xmlns=\\\'http://www.w3.org/2000/svg\\\' viewBox=\\\'0 0 1 1\\\'/>\'" />',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="background:linear-gradient(135deg,#1c1040,#0e0e20);'
            'height:280px;display:flex;align-items:center;justify-content:center;">'
            '<span style="font-size:3.5rem;">🛍️</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div style="padding:1rem 1.1rem;">', unsafe_allow_html=True)

    # Platform + score row
    badge_col, score_col = st.columns([2, 1])
    with badge_col:
        plat_cls = f"plat-{card.platform.lower()}" if card.platform else ""
        st.markdown(f'<span class="{plat_cls}">{plat_badge}</span>', unsafe_allow_html=True)
        if getattr(card, "rating", 0) > 0:
            stars = "★" * int(card.rating) + "☆" * (5 - int(card.rating))
            st.markdown(f'<div style="color:#FFD700;font-size:.82rem;margin-top:.3rem;">{stars} {card.rating:.1f}</div>', unsafe_allow_html=True)
    with score_col:
        st.markdown(f'<div class="score-badge">🎯 {score_pct}%</div>', unsafe_allow_html=True)

    # Product info
    st.markdown(f'<div style="font-size:1.05rem;font-weight:700;color:#e0d0ff;margin:.7rem 0 .2rem;">{card.name}</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:.85rem;color:#7a6a9a;margin-bottom:.4rem;">{card.brand}</div>', unsafe_allow_html=True)

    price_html = f'<span style="font-size:1.2rem;font-weight:700;color:#9d4edd;">₹{card.price:,.0f}</span>'
    if getattr(card, "original_price", None) and card.original_price > card.price:
        price_html += f' <s style="color:#555;font-size:.85rem;">₹{card.original_price:,.0f}</s>'
        if getattr(card, "discount", None):
            price_html += f' <span style="color:#52b788;font-size:.82rem;font-weight:700;">-{card.discount:.0f}%</span>'
    st.markdown(price_html, unsafe_allow_html=True)

    # Match tags
    tags = ""
    if getattr(card, "suits_body_type", False):  tags += '<span class="match-tag match-body">👤 Body Type</span>'
    if getattr(card, "suits_skin_tone", False):  tags += '<span class="match-tag match-skin">🎨 Skin Tone</span>'
    if getattr(card, "suits_occasion", False):   tags += '<span class="match-tag match-occasion">📍 Occasion</span>'
    if tags:
        st.markdown(f'<div style="margin:.5rem 0;">{tags}</div>', unsafe_allow_html=True)

    # Match reasons
    reasons = getattr(card, "match_reasons", [])
    if reasons:
        for r in reasons[:3]:
            st.markdown(f'<div style="font-size:.78rem;color:#52b788;margin:.1rem 0;">✓ {r}</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # end padding div
    st.markdown('</div>', unsafe_allow_html=True)  # end flash-card

    # Action buttons
    b1, b2, b3, b4, b5 = st.columns(5)
    action = None
    with b1:
        if st.button("♥", key=f"like_{idx}_{card.product_id}", help="Like", use_container_width=True): action = "like"
    with b2:
        if st.button("✕", key=f"pass_{idx}_{card.product_id}", help="Pass", use_container_width=True): action = "pass"
    with b3:
        in_wish = any(x.get("product_id") == card.product_id for x in st.session_state.wishlist)
        lbl = "⭐" if not in_wish else "✅"
        if st.button(lbl, key=f"wish_{idx}_{card.product_id}", help="Wishlist", use_container_width=True): action = "wishlist"
    with b4:
        if st.button("🔍", key=f"det_{idx}_{card.product_id}", help="Details", use_container_width=True): action = "details"
    with b5:
        if st.button("👗", key=f"try_{idx}_{card.product_id}", help="Try On", use_container_width=True):
            st.session_state[f"show_tryon_{card.product_id}"] = not st.session_state.get(f"show_tryon_{card.product_id}", False)

    recommender = st.session_state.get("flash_recommender")
    if recommender and action:
        try:
            result = recommender.process_action(card.product_id, action)
        except Exception:
            result = {}
        if action == "like":
            st.toast("Added to Liked ♥", icon="♥")
            if card.product_id not in [x.get("id") for x in st.session_state.liked_items]:
                st.session_state.liked_items.append(card.to_dict())
        elif action == "pass":
            st.toast("Passed ❌")
        elif action == "wishlist":
            if not any(x.get("product_id") == card.product_id for x in st.session_state.wishlist):
                st.session_state.wishlist.append(card.to_dict())
                st.toast("Added to Wishlist ⭐", icon="⭐")
        elif action == "details":
            st.session_state[f"show_details_{card.product_id}"] = True

    # Details expander
    if st.session_state.get(f"show_details_{card.product_id}"):
        with st.expander("🔗 Knowledge Graph Details", expanded=True):
            edges = getattr(card, "kg_edges", {})
            if edges:
                for k, v in edges.items():
                    st.markdown(f"**{k}:** {v}")
            else:
                st.write("Category:", card.category)
                st.write("Brand:", card.brand)
                st.write("Platform:", card.platform)
                st.write("KG Score:", f"{score_pct}%")

    # Try-On section
    if st.session_state.get(f"show_tryon_{card.product_id}"):
        st.markdown(f"### 👗 Virtual Try-On — {card.name}")
        _render_tryon_for_card(card)


def stage_5_recommendations():
    _header("✨ Your Personalized Recommendations", "Top picks curated by our Knowledge Graph + RGCN engine.")

    tab_fashion, tab_hair, tab_wardrobe = st.tabs(["👗 Fashion & Try-On", "💇 Hairstyle Studio", "🗄️ My Wardrobe"])

    # ── TAB 1: Fashion Recommendations ──────────────────────────────────────
    with tab_fashion:
        if st.session_state.recommendations is None:
            with st.spinner("🎯 Scoring products with KG + RGCN…"):
                try:
                    st.session_state.recommendations = _get_recommendations()
                except Exception as e:
                    st.error(f"Error generating recommendations: {e}")
                    logger.exception("Recommendation error")
                    return

        rec   = st.session_state.recommendations
        cards = getattr(rec, "cards", rec) if rec else []
        if isinstance(cards, list) and cards and not hasattr(cards[0], "product_id"):
            cards = []

        if not cards:
            st.info("No recommendations found. Try different preferences.")
            if st.button("← Change Preferences"):
                st.session_state.stage = 3
                st.session_state.chat_initialized = False
                st.session_state.messages         = []
                st.session_state.recommendations  = None
                st.rerun()
            return

        # Profile summary strip
        p = st.session_state.physical_profile
        prefs = st.session_state.user_preferences
        st.markdown(
            f'<div style="background:#12122a;border:1.5px solid #1e1e35;border-radius:14px;padding:.9rem 1.4rem;'
            f'display:flex;gap:2rem;flex-wrap:wrap;margin-bottom:1.5rem;">'
            f'<span style="color:#9d4edd;font-size:.85rem;">👤 {getattr(p,"body_type","?")}</span>'
            f'<span style="color:#9d4edd;font-size:.85rem;">🔷 {getattr(p,"face_shape","?")}</span>'
            f'<span style="color:#9d4edd;font-size:.85rem;">🎭 {prefs.occasion if prefs else "?".capitalize()}</span>'
            f'<span style="color:#9d4edd;font-size:.85rem;">💰 ₹{prefs.budget_range.replace("_"," ") if prefs else "?"}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        cols = st.columns(3)
        for i, card in enumerate(cards):
            with cols[i % 3]:
                _render_flash_card_custom(card, i)

        # Load more
        batch = st.session_state.get("card_batch", 0)
        if st.button("🔄 Load More Recommendations", key=f"more_{batch}"):
            try:
                recommender = st.session_state.get("flash_recommender")
                if recommender:
                    from backend.kg.rgcn import PhysicalProfile as RP, ConversationEntities as CE
                    profile = st.session_state.physical_profile
                    prefs2  = st.session_state.user_preferences
                    budget_map = {"under_500": 500, "500_2000": 2000, "2000_5000": 5000, "5000_plus": 100000}
                    rp = RP(body_type=profile.body_type, skin_tone=profile.skin_tone, face_shape=profile.face_shape)
                    ce = CE(
                        occasion=prefs2.occasion, budget=budget_map.get(prefs2.budget_range, 2000),
                        style_preferences=[prefs2.style] if prefs2.style else [],
                        preferred_colors=prefs2.preferred_colors or [],
                    )
                    more = recommender.get_more_recommendations(
                        user_state=st.session_state.user_state,
                        physical_profile=rp, conversation_entities=ce, n=3,
                    )
                    st.session_state.current_cards.extend(getattr(more, "cards", []))
                    st.session_state.card_batch += 1
                    st.rerun()
            except Exception as e:
                st.error(f"Error loading more: {e}")

    # ── TAB 2: Hairstyle Studio (embedded) ───────────────────────────────────
    with tab_hair:
        _render_hairstyle_embedded()

    # ── TAB 3: Wardrobe ──────────────────────────────────────────────────────
    with tab_wardrobe:
        _render_wardrobe()


def _render_hairstyle_embedded():
    """Hairstyle recommender embedded inside the recommendations tab."""
    hcol, bcol = st.columns([3, 1])
    with hcol:
        st.subheader("💇 AI Hairstyle Recommender")
        st.markdown("Uses the same photo you uploaded in Stage 1. Analyse your face and generate a new hairstyle.")
    with bcol:
        st.markdown('<div class="back-btn">', unsafe_allow_html=True)
        if st.button("Open Full Hairstyle Studio →", use_container_width=True, key="emb_open_hair"):
            st.session_state.app_mode = "hairstyle"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    img_bytes = st.session_state.get("uploaded_image")
    if not img_bytes:
        st.warning("⚠️ No photo found. Please upload your photo in Stage 1.")
        return

    left, right = st.columns([1, 1.35])

    with left:
        st.image(img_bytes, caption="Your photo", use_container_width=True)

        if st.session_state.hs_features is None:
            if st.button("🔍 Analyse Face for Hairstyle", type="primary", use_container_width=True, key="emb_hair_analyse"):
                with st.status("Analysing…", expanded=True) as status:
                    st.write("⬛ Cropping face…")
                    cropped   = _crop_face(img_bytes)
                    processed = _compress_image(cropped)
                    st.write("✅ Face prepared")
                    st.write("⬛ Running LLaVA…")
                    try:
                        from backend.hairstyle.vlm_client import call_hairstyle_vlm
                        raw = call_hairstyle_vlm(processed)
                    except Exception as e:
                        st.error(f"❌ VLM error: {e}")
                        return
                    if not raw:
                        st.error("VLM returned empty response.")
                        return
                    st.write("✅ Analysis complete")
                    from backend.hairstyle.parser import parse_hairstyle_vlm_output
                    from backend.hairstyle.recommender import recommend_hairstyles
                    features = parse_hairstyle_vlm_output(raw)
                    recs     = recommend_hairstyles(features)
                    st.session_state.hs_features      = features
                    st.session_state.hs_recs          = recs
                    st.session_state.hs_idx           = 0
                    st.session_state.hs_images        = {}
                    st.session_state.hs_analysis_done = True
                    status.update(label="✅ Done!", state="complete")
                st.rerun()

        if st.session_state.hs_features:
            st.markdown("#### 🧬 Facial Features")
            _feature_grid(st.session_state.hs_features)
            if st.button("🔄 Re-analyse", key="emb_reanalyse"):
                st.session_state.hs_features = None
                st.session_state.hs_recs     = []
                st.session_state.hs_idx      = 0
                st.session_state.hs_images   = {}
                st.rerun()

    with right:
        if not st.session_state.hs_recs:
            st.markdown('<div class="hair-placeholder"><div style="font-size:3rem;">💇</div><div style="font-weight:600;margin-top:.5rem;">Analyse your face to see hairstyle recommendations</div></div>', unsafe_allow_html=True)
            return

        recs = st.session_state.hs_recs
        idx  = st.session_state.hs_idx
        cur  = recs[idx]

        st.markdown("#### 💈 Recommendations")
        chips = ""
        for i, r in enumerate(recs):
            act = "style-chip-active" if i == idx else ""
            chips += f'<span class="style-chip {act}">#{i+1} {r.name}</span> '
        st.markdown(chips, unsafe_allow_html=True)
        st.info(f"**{cur.name}** — {cur.reason}")

        gen_col, nav_col = st.columns([2, 1])
        style_key = cur.name
        already   = style_key in st.session_state.hs_images

        with gen_col:
            lbl = f"✨ {'Regenerate' if already else 'Generate'} '{cur.name}'"
            if st.button(lbl, type="primary", use_container_width=True, key=f"emb_hair_gen_{idx}"):
                with st.spinner(f"Generating **{cur.name}**…"):
                    try:
                        from backend.hairstyle.replicate_generator import generate_hairstyle_image
                        orig_pil = _bytes_to_pil(img_bytes)
                        result   = generate_hairstyle_image(orig_pil, cur.prompt_style, st.session_state.hs_features)
                        st.session_state.hs_images[style_key] = result
                        st.rerun()
                    except EnvironmentError as e:
                        st.error(f"🔑 {e}")
                    except Exception as e:
                        st.error(f"❌ {e}")
        with nav_col:
            if len(recs) > 1:
                nxt = (idx + 1) % len(recs)
                if st.button(f"→ #{nxt+1}", use_container_width=True, key=f"emb_hair_nav_{idx}"):
                    st.session_state.hs_idx = nxt
                    st.rerun()

        if style_key in st.session_state.hs_images:
            result_img = st.session_state.hs_images[style_key]
            c1, c2 = st.columns(2)
            with c1: st.image(img_bytes, caption="Original", use_container_width=True)
            with c2:
                st.markdown('<div class="tryon-result-frame">', unsafe_allow_html=True)
                st.image(result_img, caption=f"✨ {cur.name}", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            st.download_button(
                "⬇️ Download",
                _pil_to_bytes(result_img),
                file_name=f"hair_{cur.name.lower().replace(' ','_')}.png",
                mime="image/png", use_container_width=True,
            )
        else:
            st.markdown('<div class="hair-placeholder"><div style="font-size:2.5rem;">✨</div><div style="font-weight:600;margin-top:.5rem;">Click Generate to create your look</div></div>', unsafe_allow_html=True)


def _render_wardrobe():
    liked_items = st.session_state.liked_items
    wishlist    = st.session_state.wishlist

    tab_liked, tab_wish = st.tabs([f"♥ Liked ({len(liked_items)})", f"⭐ Wishlist ({len(wishlist)})"])

    with tab_liked:
        if not liked_items:
            st.info("No liked items yet. Click ♥ on any recommendation to save it here.")
        else:
            cols = st.columns(3)
            for i, item in enumerate(liked_items):
                with cols[i % 3]:
                    st.markdown(f"**{item.get('name','?')}**")
                    st.write(f"₹{item.get('price', 0):,.0f} · {item.get('brand','')}")

    with tab_wish:
        if not wishlist:
            st.info("No wishlist items yet. Click ⭐ on any recommendation to save it here.")
        else:
            cols = st.columns(3)
            for i, item in enumerate(wishlist):
                with cols[i % 3]:
                    if item.get("image_url"):
                        st.image(item["image_url"], use_container_width=True)
                    st.markdown(f"**{item.get('name','?')}**")
                    st.write(f"₹{item.get('price', 0):,.0f} · {item.get('brand','')}")
                    if item.get("product_url"):
                        st.link_button("🛍️ Shop Now", item["product_url"], use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# COSTUME GENERATOR ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def render_costume():
    stage = st.session_state.stage
    if   stage == 1: stage_1_upload()
    elif stage == 2: stage_2_analyze()
    elif stage == 3: stage_3_chat()
    elif stage == 4: stage_4_build()
    elif stage >= 5: stage_5_recommendations()

    # Debug panel
    with st.expander("🔧 Debug Info", expanded=False):
        st.write(f"Stage: {st.session_state.stage} | Session: {st.session_state.session_id[:8]}")
        if st.session_state.physical_profile:
            p = st.session_state.physical_profile
            st.write(f"Profile — Face: {p.face_shape} | Body: {p.body_type} | Skin: {p.skin_tone}")
        if st.session_state.chat_entities:
            st.write("Chat entities:", st.session_state.chat_entities)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    _init()
    render_sidebar()

    mode = st.session_state.app_mode
    if   mode == "landing":   render_landing()
    elif mode == "costume":   render_costume()
    elif mode == "hairstyle": render_hairstyle_standalone()
    else:
        render_landing()


if __name__ == "__main__":
    main()


