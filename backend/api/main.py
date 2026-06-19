"""
StyleAI FastAPI Backend
-----------------------
Industry-grade REST + WebSocket API wrapping the existing ML pipeline.

Endpoints:
  GET  /api/health                  — health check
  POST /api/session/start           — create or load session
  POST /api/upload                  — Stage 1+2: image split + profile build
  WS   /api/chat/{session_id}       — Stage 3: real-time Llama conversation
  POST /api/recommend               — Stage 4+5: fusion + KG graph scoring
  POST /api/wishlist/add            — save liked item
  GET  /api/wishlist/{session_id}   — get wishlist

Run from project root:
  uvicorn backend.api.main:app --reload --port 8000
"""

import os
import sys
import uuid
import logging
import base64
from io import BytesIO
from typing import Optional, Dict, Any, List

# ── Ensure project root is always on sys.path ──────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fastapi import (
    FastAPI, UploadFile, File, Form, HTTPException,
    WebSocket, WebSocketDisconnect
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import uvicorn

# ── Project imports ────────────────────────────────────────────────────────
from backend.db.session_store import (
    create_session, save_physical_profile, save_preferences,
    save_conversation, save_user_state, save_wishlist,
    load_session, list_sessions,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(name)s │ %(message)s")
logger = logging.getLogger("styleai.api")

# ── App setup ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="StyleAI API",
    description="Industry-grade Fashion AI backend — Next.js ready",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global singletons (loaded once at startup) ─────────────────────────────
_image_splitter = None
_face_analyzer = None
_body_analyzer = None
_profile_builder = None
_state_builder = None
_fashion_kg = None
_kg_scorer = None
_chat_engines: Dict[str, Any] = {}


def _get_image_splitter():
    global _image_splitter
    if _image_splitter is None:
        from backend.cv.image_splitter import ImageSplitter
        _image_splitter = ImageSplitter()
    return _image_splitter


def _get_face_analyzer():
    global _face_analyzer
    if _face_analyzer is None:
        from backend.vlm.face_analyzer import FaceAnalyzer
        _face_analyzer = FaceAnalyzer()
    return _face_analyzer


def _get_body_analyzer():
    global _body_analyzer
    if _body_analyzer is None:
        from backend.vlm.body_analyzer import BodyAnalyzer
        _body_analyzer = BodyAnalyzer()
    return _body_analyzer


def _get_profile_builder():
    global _profile_builder
    if _profile_builder is None:
        from backend.vlm.physical_profile import PhysicalProfileBuilder
        _profile_builder = PhysicalProfileBuilder()
    return _profile_builder


def _get_state_builder():
    global _state_builder
    if _state_builder is None:
        from backend.fusion.user_state_builder import UserStateBuilder
        _state_builder = UserStateBuilder()
    return _state_builder


def _get_kg_and_scorer():
    global _fashion_kg, _kg_scorer
    if _fashion_kg is None:
        from backend.kg.fashion_kg import FashionKG
        from backend.kg.rgcn import KGScorer
        _fashion_kg = FashionKG()
        try:
            _fashion_kg.load_crawled_data()
            _fashion_kg.build_edges()
        except Exception as e:
            logger.warning(f"KG seed data not loaded: {e}")
        _kg_scorer = KGScorer(_fashion_kg)
    return _fashion_kg, _kg_scorer


# ── Pydantic models ────────────────────────────────────────────────────────

class SessionResponse(BaseModel):
    session_id: str
    message: str
    stage: int = 1
    existing_state: Optional[Dict[str, Any]] = None


class AnalyzeRequest(BaseModel):
    session_id: str
    face_base64: Optional[str] = None
    body_base64: Optional[str] = None


class WishlistItem(BaseModel):
    session_id: str
    product_id: str
    product_data: Dict[str, Any]


# ── Helper ─────────────────────────────────────────────────────────────────

def _decode_b64_image(b64_str: str):
    """Decode base64 → PIL Image, strip data-URI prefix if present."""
    from PIL import Image
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(b64_str)))


class _MockObj:
    """Lightweight attribute-access wrapper around a dict."""
    def __init__(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)

    def get(self, key, default=None):
        return getattr(self, key, default)


# ══════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════

@app.get("/api/health")
async def health():
    return {"status": "healthy", "version": "2.0.0"}


# ── Session ────────────────────────────────────────────────────────────────

@app.post("/api/session/start", response_model=SessionResponse)
async def start_session(session_id: Optional[str] = None):
    """Create a new session or reload an existing one."""
    if session_id:
        data = load_session(session_id)
        if data:
            return SessionResponse(
                session_id=session_id,
                message="Session loaded",
                stage=data.get("stage", 1),
                existing_state=data,
            )
        logger.warning(f"Session {session_id} not found — creating fresh.")

    new_id = str(uuid.uuid4())
    create_session(new_id)
    return SessionResponse(session_id=new_id, message="New session created")


# ── Stage 1 + 2 · Upload & Profile ────────────────────────────────────────

@app.post("/api/upload")
async def upload_photo(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
):
    """
    Receive a full-body photo.
    Runs YOLO split (Stage 1) + VLM face & body analysis (Stage 2).
    Returns face_crop, body_crop as base64 + the built PhysicalProfile.
    """
    try:
        image_bytes = await file.read()

        # Create session if none
        if not session_id:
            session_id = str(uuid.uuid4())
            create_session(session_id)

        # Stage 1 — CV Split
        splitter = _get_image_splitter()
        split = splitter.split(image_bytes)

        if not split.success:
            raise HTTPException(status_code=400, detail=f"CV split failed: {split.error}")

        # Stage 2 — VLM Analysis
        face_analysis = None
        body_analysis = None

        if split.face_crop:
            fa = _get_face_analyzer()
            face_analysis = fa.analyze(split.face_crop)

        if split.body_crop:
            ba = _get_body_analyzer()
            body_analysis = ba.analyze(split.body_crop)

        if not face_analysis or not body_analysis:
            raise HTTPException(status_code=422, detail="Could not complete face/body analysis.")

        # Build PhysicalProfile
        pb = _get_profile_builder()
        profile = pb.build(face_analysis, body_analysis, session_id)

        # Persist
        save_physical_profile(session_id, profile.to_dict())

        return {
            "success": True,
            "session_id": session_id,
            "face_crop_b64": split.face_as_base64(),
            "body_crop_b64": split.body_as_base64(),
            "profile": profile.to_dict(),
            "warnings": split.warnings,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload error")
        raise HTTPException(status_code=500, detail=str(e))


# ── Stage 3 · Conversational Chat (WebSocket) ──────────────────────────────

@app.websocket("/api/chat/{session_id}")
async def ws_chat(websocket: WebSocket, session_id: str):
    """
    Real-time streaming chat via WebSocket.
    Client sends plain-text messages; server streams JSON chunks:
      {"type": "chunk",    "content": "<text>"}
      {"type": "complete", "content": "<full_response>"}
      {"type": "finished", "preferences": {...}}   ← when conversation done
    """
    await websocket.accept()
    logger.info(f"[WS] session {session_id} connected")

    try:
        session_data = load_session(session_id)
        if not session_data or not session_data.get("physical_profile"):
            await websocket.send_json({"type": "error", "content": "Profile not found. Upload a photo first."})
            return

        # Build or retrieve ChatEngine
        if session_id not in _chat_engines:
            from backend.llm.chat_engine import ChatEngine
            profile_dict = session_data["physical_profile"]
            profile_obj = _MockObj(profile_dict)
            # Provide fashion_notes as dict (required by ChatEngine)
            if not hasattr(profile_obj, "fashion_notes"):
                profile_obj.fashion_notes = {}
            engine = ChatEngine(profile_obj, session_id=session_id)
            _chat_engines[session_id] = engine

            # Send opening message immediately
            try:
                opening = engine.get_opening_message()
            except Exception:
                opening = (
                    "Hi! 👋 I've analysed your photo. What occasion are you dressing for?\n"
                    "💍 Wedding | 💼 Office | 🎉 Party | ☕ Casual | 🪔 Festive | 💕 Date"
                )
            await websocket.send_json({"type": "opening", "content": opening})

        engine = _chat_engines[session_id]

        while True:
            raw = await websocket.receive_text()
            user_msg = raw.strip()
            if not user_msg:
                continue

            full_response = ""
            try:
                for chunk in engine.stream_response(user_msg):
                    full_response += chunk
                    await websocket.send_json({"type": "chunk", "content": chunk})
            except Exception as e:
                logger.warning(f"[WS] stream error: {e}")
                full_response = engine.process_message(user_msg)

            await websocket.send_json({"type": "complete", "content": full_response})

            # Persist conversation turn
            history = [
                {"role": t.turn_number, "user": t.user_message, "bot": t.bot_message}
                for t in engine.conversation_history
            ]
            save_conversation(session_id, history)

            # Check completion
            if engine._is_complete or engine.is_complete():
                prefs = engine.get_user_preferences()
                save_preferences(session_id, prefs.to_dict())
                await websocket.send_json({
                    "type": "finished",
                    "preferences": prefs.to_dict(),
                })

    except WebSocketDisconnect:
        logger.info(f"[WS] session {session_id} disconnected")
    except Exception as e:
        logger.exception(f"[WS] fatal error: {e}")
        try:
            await websocket.send_json({"type": "error", "content": str(e)})
        except Exception:
            pass


# ── Stage 4 + 5 · State Builder + KG Recommend ────────────────────────────

@app.post("/api/recommend")
async def get_recommendations(session_id: str = Form(...)):
    """
    Fuse the UserState vector (Stage 4) and score products via
    FashionKG + RGCN (Stage 5). Returns top-10 flash cards as JSON.
    """
    try:
        data = load_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="Session not found")
        if not data.get("physical_profile"):
            raise HTTPException(status_code=400, detail="Upload a photo first (profile missing).")
        if not data.get("user_preferences"):
            raise HTTPException(status_code=400, detail="Complete the chat first (preferences missing).")

        profile_obj = _MockObj(data["physical_profile"])
        prefs_obj   = _MockObj(data["user_preferences"])
        history     = list(data.get("conversation_history") or [])

        # Stage 4 — Fusion
        sb = _get_state_builder()
        user_state = sb.build_state(profile_obj, prefs_obj, session_id, history)
        save_user_state(session_id, user_state.to_dict())

        # Stage 5 — Live Web Recommendation + KG Scoring
        from backend.kg.crawler import FashionCrawler
        from backend.kg.rgcn import (
            PhysicalProfile as RGCNProfile,
            ConversationEntities,
            ProductCard,
        )
        
        crawler = FashionCrawler()
        fashion_kg, kg_scorer = _get_kg_and_scorer()
        
        occ = getattr(prefs_obj, "occasion", "casual")
        sty = getattr(prefs_obj, "style", "western")
        bdg_range = getattr(prefs_obj, "budget_range", "500_2000")
        
        # Build search queries
        category_queries = [
            f"{occ} {sty} outfit",
            f"accessories for {occ} {sty}",
            f"shoes for {occ} {sty}"
        ]
        
        web_cards = []
        for q in category_queries:
            try:
                web_products = await crawler.live_search(q, limit=5)
                for p in web_products:
                    web_cards.append(ProductCard(
                        id=p.id,
                        name=p.name,
                        brand=p.brand,
                        price=p.price,
                        image_url=p.image_url,
                        product_url=p.product_url,
                        platform=p.platform,
                        category=p.category or "Fashion",
                        match_score=0.9,
                        p_rec=0.88, # Slightly higher weight for live/fresh products
                        reasons=[f"Fresh match for your {occ} request."]
                    ))
            except Exception as e:
                logger.warning(f"Live search for '{q}' failed: {e}")
        
        # KG Recommendation
        rgcn_profile = RGCNProfile(
            body_type=getattr(profile_obj, "body_type", "rectangle"),
            skin_tone=getattr(profile_obj, "skin_tone", "medium"),
            face_shape=getattr(profile_obj, "face_shape", "oval"),
        )
        
        _budget_map = {"under_500": 500, "500_2000": 2000, "2000_5000": 5000, "5000_plus": 100_000}
        b_max = _budget_map.get(bdg_range, 2000)
        
        conv_entities = ConversationEntities(
            occasion          = occ,
            budget            = b_max,
            budget_range      = bdg_range,
            style_preferences = [sty],
            preferred_colors  = list(getattr(prefs_obj, "preferred_colors", []) or []),
            negative_styles   = list(getattr(prefs_obj, "negative_styles",  []) or []),
        )
        
        kg_products = fashion_kg.get_compatible_products(conv_entities)
        scored_kg = kg_scorer.score_products(user_state, rgcn_profile, conv_entities, kg_products)
        
        # Merge and Deduplicate
        all_cards = web_cards + scored_kg
        unique_cards = []
        seen_names = set()
        for c in all_cards:
            if c.name.lower() not in seen_names:
                unique_cards.append(c)
                seen_names.add(c.name.lower())
        
        final_cards = sorted(unique_cards, key=lambda x: x.p_rec, reverse=True)[:15]

        # Hairstyle Advice
        f_shape = str(getattr(profile_obj, "face_shape", "oval")).lower()
        hairstyle_tips = {
            "round": "Side-parted layers or high buns to elongate the face.",
            "oval": "Almost any style works! A sleek bob or long waves would look stunning.",
            "square": "Soft bangs or wispy layers to soften the jawline.",
            "heart": "Chin-length bobs or side-swept fringes to balance the forehead.",
            "diamond": "Fullness at the chin or tucked-behind-ear styles.",
            "oblong": "Volume on the sides or a blunt fringe to shorten the face length."
        }
        h_adv = hairstyle_tips.get(f_shape, "Experiment with soft layers for a balanced look.")

        return {
            "success": True,
            "session_id": session_id,
            "cards": [c.to_dict() for c in final_cards],
            "hairstyle_advice": h_adv
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Recommend error")
        raise HTTPException(status_code=500, detail=str(e))


# ── Wishlist ───────────────────────────────────────────────────────────────

@app.post("/api/wishlist/add")
async def add_to_wishlist(item: WishlistItem):
    data = load_session(item.session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found")
    wishlist = data.get("wishlist") or []
    if not any(w.get("product_id") == item.product_id for w in wishlist):
        wishlist.append({"product_id": item.product_id, **item.product_data})
    save_wishlist(item.session_id, wishlist)
    return {"success": True, "wishlist_count": len(wishlist)}


@app.get("/api/wishlist/{session_id}")
async def get_wishlist(session_id: str):
    data = load_session(session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "wishlist": data.get("wishlist") or []}


# ── Entry ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("backend.api.main:app", host="0.0.0.0", port=8000, reload=True)
