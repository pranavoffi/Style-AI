"""
physical_profile.py
------------------
Stage 2c — Physical Profile Builder.

Merges FaceAnalysis and BodyAnalysis into a unified PhysicalProfile
with rule-based fashion recommendations (no LLM needed).

Dependencies:
    pip install redis

Usage:
    builder = PhysicalProfileBuilder()
    profile = builder.build(face_analysis, body_analysis, session_id="abc123")
    # profile.face_shape, profile.body_type, profile.fashion_notes, etc.
"""

import json
import uuid
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Dict, List, Any

# Try to import Redis, fallback to in-memory if unavailable
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

# Module-level flag to suppress repeat Redis warnings
_redis_warned = False

from .face_analyzer import FaceAnalysis
from .body_analyzer import BodyAnalysis

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class PhysicalProfile:
    """Unified physical profile combining face + body analysis."""
    # Core attributes
    face_shape: str = "unknown"
    skin_tone: str = "unknown"
    undertone: str = "unknown"  # cool/warm/neutral
    body_type: str = "unknown"
    silhouette: str = "unknown"
    
    # Proportions
    proportions: str = "unknown"
    shoulder_width: str = "unknown"
    waist_definition: str = "unknown"
    hip_shape: str = "unknown"
    height_estimate: str = "unknown"
    
    # Metadata
    confidence: Dict[str, float] = field(default_factory=dict)
    fashion_notes: Dict[str, Any] = field(default_factory=dict)
    session_id: str = ""
    created_at: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# ─────────────────────────────────────────────
# Rule-Based Fashion Notes Generator
# ─────────────────────────────────────────────

class FashionNotesGenerator:
    """
    Generates fashion recommendations based on physical attributes.
    Uses rule-based logic (no LLM) for quick suggestions.
    """
    
    # Skin tone to undertone mapping (simplified)
    SKIN_TONE_UNDERTONE = {
        "fitzpatrick i": "cool",
        "fitzpatrick ii": "cool",
        "fitzpatrick iii": "neutral",
        "fitzpatrick iv": "warm",
        "fitzpatrick v": "warm",
        "fitzpatrick vi": "warm",
    }
    
    # Skin tone to recommended colors
    SKIN_TONE_COLORS = {
        "fitzpatrick i": ["pastels", "soft blues", "rose", "lavender", " jewel tones"],
        "fitzpatrick ii": ["warm reds", "gold", "orange", "earth tones", "coral"],
        "fitzpatrick iii": ["rich jewel tones", "warm browns", "olive green", "terracotta"],
        "fitzpatrick iv": ["bright colors", "gold", "orange", "warm red", "emerald"],
        "fitzpatrick v": ["bright bold colors", "gold", "orange", "purple", "teal"],
        "fitzpatrick vi": ["bright colors", "white", "pastels", "bold patterns", "black"],
    }
    
    # Face shape to necklines
    FACE_SHAPE_NECKLINES = {
        "oval": ["V-neck", "crew neck", "boat neck", "sweetheart"],
        "round": ["V-neck", "scoop neck", "long necklaces"],
        "square": ["V-neck", "round neck", "off-shoulder"],
        "heart": ["scoop neck", "boat neck", "V-neck"],
        "oblong": ["boat neck", "cowl neck", "ruffled"],
        "diamond": ["scoop neck", "halter", "statement earrings"],
        "triangle": ["boat neck", "ruffled", "statement necklaces"],
        "rectangle": ["V-neck", "peplum", "belts"],
    }
    
    # Body type to clothing styles
    BODY_TYPE_STYLES = {
        "hourglass": ["fitted", "wrap dresses", "high-waisted", "cinched waist"],
        "pear": ["A-line", "wide-leg pants", "fitted top", "empire waist"],
        "apple": ["A-line", "empire waist", "wrap dresses", "tunic tops"],
        "rectangle": ["layered", "belted", "curved silhouettes", "ruffles"],
        "inverted_triangle": ["A-line", "wide-leg", "v-neck", "patterns on bottom"],
    }
    
    # Body type to avoid
    BODY_TYPE_AVOID = {
        "hourglass": ["boxy", "straight cuts", "overly loose"],
        "pear": ["tight bottoms", "crop tops"],
        "apple": ["tight waist", "high-waisted tight"],
        "rectangle": ["baggy", "very loose"],
        "inverted_triangle": ["structured shoulders", "puff sleeves"],
    }
    
    # Height recommendations
    HEIGHT_STYLES = {
        "petite": ["fitted", "short jackets", "high-waisted", "vertical stripes OK"],
        "average": ["most styles work", "proportional"],
        "tall": ["long dresses", "maxi", "wide-leg", "layered"],
    }
    
    @staticmethod
    def _safe_str(val: Any) -> str:
        """Safely convert any value to string, handling dicts if they leak in."""
        if val is None:
            return "unknown"
        if isinstance(val, dict):
            # If it's a dict like {"value": "Oval", "confidence": 0.9}, extract value
            return str(val.get("value", val.get("name", str(val)))).lower()
        return str(val).lower()

    @classmethod
    def generate(cls, face: FaceAnalysis, body: BodyAnalysis) -> Dict[str, Any]:
        """Generate fashion notes based on face and body analysis."""
        
        notes = {
            "recommended_necklines": [],
            "recommended_colors": [],
            "clothing_styles": [],
            "proportion_tips": [],
            "shoulder_tips": [],
            "avoid": [],
        }
        
        # Determine undertone from skin tone
        skin = cls._safe_str(face.skin_tone)
        undertone = cls.SKIN_TONE_UNDERTONE.get(skin, "neutral")
        
        # Get colors for skin tone
        colors = cls.SKIN_TONE_COLORS.get(skin, ["neutral colors", "pastels"])
        notes["recommended_colors"] = colors
        
        # Get necklines for face shape
        face_shape = cls._safe_str(face.face_shape)
        necklines = cls.FACE_SHAPE_NECKLINES.get(face_shape, ["V-neck", "round neck"])
        notes["recommended_necklines"] = necklines
        
        # Get styles for body type
        body_type = cls._safe_str(body.body_type)
        styles = cls.BODY_TYPE_STYLES.get(body_type, ["comfortable fits"])
        notes["clothing_styles"] = styles
        
        # Get avoid list for body type
        avoid = cls.BODY_TYPE_AVOID.get(body_type, [])
        notes["avoid"] = avoid
        
        # Height-based tips
        height = cls._safe_str(body.height_estimate)
        height_tips = cls.HEIGHT_STYLES.get(height, ["choose proportional fits"])
        notes["proportion_tips"] = height_tips
        
        # Shoulder tips
        shoulder = body.shoulders.lower()
        if "broad" in shoulder or "wide" in shoulder:
            notes["shoulder_tips"] = [
                "Avoid puff sleeves",
                "V-neck flatters broad shoulders",
                "Structured jackets can balance",
            ]
        elif "narrow" in shoulder or "slender" in shoulder:
            notes["shoulder_tips"] = [
                "Puff sleeves add volume",
                "Layered looks add dimension",
                "Bold patterns on top",
            ]
        else:
            notes["shoulder_tips"] = ["Most shoulder styles work"]
        
        return notes


# ─────────────────────────────────────────────
# Profile Builder
# ─────────────────────────────────────────────

class PhysicalProfileBuilder:
    """
    Builds a unified PhysicalProfile from FaceAnalysis and BodyAnalysis.
    
    Usage:
        builder = PhysicalProfileBuilder()
        profile = builder.build(face_analysis, body_analysis, session_id="abc")
    """
    
    REDIS_KEY_PREFIX = "fashionbot:profile:"
    CACHE_TTL = 86400  # 24 hours
    
    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._local_cache: Dict[str, PhysicalProfile] = {}
        
        # Try to connect to Redis if not provided
        global _redis_warned
        if self._redis is None and REDIS_AVAILABLE:
            try:
                self._redis = redis.Redis(host='localhost', port=6379, db=0)
                self._redis.ping()
                logger.info("Connected to Redis")
            except Exception as e:
                if not _redis_warned:
                    logger.warning(f"Redis unavailable — using in-memory cache")
                    _redis_warned = True
                self._redis = None
    
    def build(
        self, 
        face: FaceAnalysis, 
        body: BodyAnalysis, 
        session_id: Optional[str] = None
    ) -> PhysicalProfile:
        """
        Build PhysicalProfile from face and body analysis.
        
        Parameters
        ----------
        face : FaceAnalysis
            Output from FaceAnalyzer
        body : BodyAnalysis
            Output from BodyAnalyzer
        session_id : str, optional
            Session ID for caching. Auto-generated if not provided.
            
        Returns
        -------
        PhysicalProfile
            Unified profile with fashion recommendations
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        # Generate fashion notes (rule-based)
        fashion_notes = FashionNotesGenerator.generate(face, body)
        
        # Determine undertone
        undertone = "neutral"
        skin_lower = face.skin_tone.lower()
        if "i" in skin_lower or "ii" in skin_lower:
            undertone = "cool"
        elif "iv" in skin_lower or "v" in skin_lower or "vi" in skin_lower:
            undertone = "warm"
        
        # Map body analysis fields
        hip_shape = body.hips if body.hips else "unknown"
        
        # Build profile
        # FIX: Add isinstance guards for confidence fields which may be floats from fallback
        face_conf = face.confidence
        body_conf = body.confidence
        
        # Guard against float confidence from fallback
        if not isinstance(face_conf, dict):
            val = float(face_conf) if isinstance(face_conf, (int, float)) else 0.5
            logger.warning(f"[FLOAT_BUG_FIX] face.confidence type={type(face_conf).__name__} value={repr(face_conf)}, using {val}")
            face_conf = {"overall": val}
        if not isinstance(body_conf, dict):
            val = float(body_conf) if isinstance(body_conf, (int, float)) else 0.5
            logger.warning(f"[FLOAT_BUG_FIX] body.confidence type={type(body_conf).__name__} value={repr(body_conf)}, using {val}")
            body_conf = {"overall": val}
        
        profile = PhysicalProfile(
            # Core
            face_shape=face.face_shape,
            skin_tone=face.skin_tone,
            undertone=undertone,
            body_type=body.body_type,
            silhouette=body.silhouette,
            
            # Proportions
            proportions=body.legs,  # short_legs/balanced/long_legs
            shoulder_width=body.shoulders,
            waist_definition=body.waist_definition,
            hip_shape=hip_shape,
            height_estimate=body.height_estimate,
            
            # Metadata
            confidence={
                "face": face_conf.get("overall", 0.5),
                "body": body_conf.get("overall", 0.5),
            },
            fashion_notes=fashion_notes,
            session_id=session_id,
            created_at=datetime.utcnow().isoformat(),
        )
        
        # Cache the profile
        self._cache_profile(session_id, profile)
        
        return profile
    
    def _cache_profile(self, session_id: str, profile: PhysicalProfile):
        """Cache profile in Redis or local memory."""
        
        # Try Redis first
        if self._redis:
            try:
                key = f"{self.REDIS_KEY_PREFIX}{session_id}"
                self._redis.setex(
                    key, 
                    self.CACHE_TTL, 
                    profile.to_json()
                )
                logger.info(f"Cached profile to Redis: {session_id}")
                return
            except Exception as e:
                logger.warning(f"Redis cache failed: {e}")
        
        # Fallback to local cache
        self._local_cache[session_id] = profile
        logger.info(f"Cached profile locally: {session_id}")
    
    def get(self, session_id: str) -> Optional[PhysicalProfile]:
        """Retrieve cached profile."""
        
        # Try Redis first
        if self._redis:
            try:
                key = f"{self.REDIS_KEY_PREFIX}{session_id}"
                data = self._redis.get(key)
                if data:
                    return PhysicalProfile(**json.loads(data))
            except Exception as e:
                logger.warning(f"Redis retrieval failed: {e}")
        
        # Fallback to local cache
        return self._local_cache.get(session_id)
    
    def delete(self, session_id: str):
        """Delete cached profile."""
        
        if self._redis:
            try:
                key = f"{self.REDIS_KEY_PREFIX}{session_id}"
                self._redis.delete(key)
            except Exception:
                pass
        
        self._local_cache.pop(session_id, None)


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from .face_analyzer import FaceAnalysis
    from .body_analyzer import BodyAnalysis
    
    # Create mock inputs
    face = FaceAnalysis(
        gender="female",
        face_shape="oval",
        skin_tone="Fitzpatrick III",
        hair="long black",
        confidence={"overall": 0.8}
    )
    
    body = BodyAnalysis(
        gender_presentation="feminine",
        body_type="hourglass",
        silhouette="curvy",
        height_estimate="average",
        waist_definition="defined",
        shoulders="balanced medium",
        confidence={"overall": 0.8}
    )
    
    # Build profile
    builder = PhysicalProfileBuilder()
    profile = builder.build(face, body, session_id="test123")
    
    print("Physical Profile:")
    print(json.dumps(profile.to_dict(), indent=2))
