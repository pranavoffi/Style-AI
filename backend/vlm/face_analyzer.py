"""
face_analyzer.py
----------------
Stage 2a — Face Analyzer using LLaVA 7B via Ollama.

Analyzes facial features from a cropped face image and extracts
structured attributes for fashion recommendations.

Dependencies:
    pip install ollama Pillow

Usage:
    analyzer = FaceAnalyzer()
    result = analyzer.analyze(face_pil_image)
    # result.gender, result.face_shape, result.skin_tone, etc.
"""

import io
import base64
import json
import re
import os
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, List

# Check for mock mode
MOCK_MODE = os.environ.get("MOCK_MODE", "0") == "1"

try:
    import ollama
except ImportError:
    ollama = None

try:
    from PIL import Image
except ImportError:
    Image = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class FaceAnalysis:
    """Structured output from face analysis."""
    gender: str = "unknown"
    face_shape: str = "unknown"  # oval/round/square/heart/oblong/diamond/triangle/rectangle
    skin_tone: str = "unknown"    # Fitzpatrick I-VI
    undertone: str = ""
    skin_tone_fitzpatrick: str = ""
    hair: str = "unknown"
    eyebrows: str = "unknown"
    eyes: str = "unknown"
    nose: str = "unknown"
    lips: str = "unknown"
    beard: str = "none"
    head_pose: str = "neutral"
    distinct_features: List[str] = field(default_factory=list)
    confidence: dict = field(default_factory=dict)
    source: str = "ollama"  # ollama or fallback
    
    # Additional fields for fashion recommendations (from VLM response or fallback)
    eye_shape: str = "Almond"
    jaw_definition: str = "Medium"
    forehead_width: str = "Medium"
    cheekbone_prominence: str = "Medium"
    neckline_recommendations: List[str] = field(default_factory=lambda: ["V-neck", "Scoop neck", "Square neck"])
    avoid_necklines: List[str] = field(default_factory=lambda: ["Turtleneck", "Crew neck"])
    color_palette: List[str] = field(default_factory=lambda: ["#E2725B", "#228B22", "#F7E7CE", "#0047AB", "#800020"])
    avoid_colors: List[str] = field(default_factory=lambda: ["#F5F5DC", "#FFFACD", "#F0FFF0"])
    earring_styles: List[str] = field(default_factory=lambda: ["Hoops", "Drop earrings", "Studs"])
    styling_notes: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────
# Prompt Template - Industry Accurate
# ─────────────────────────────────────────────

FACE_ANALYSIS_PROMPT = """You are a high-end personal stylist and facial aesthetics expert for a luxury fashion house.
Analyze the provided face image with extreme precision for a personalized style profile.

Return ONLY a valid JSON object with these exact keys:
{
  "face_shape": "Oval" | "Round" | "Square" | "Heart" | "Diamond" | "Oblong" | "Rectangle",
  "skin_tone": "Porcelain/Fair" | "Light/Beige" | "Medium/Wheatish" | "Tan/Olive" | "Deep/Brown" | "Ebony/Rich",
  "undertone": "Cool (Veins look blue/purple)" | "Warm (Veins look green)" | "Neutral",
  "skin_tone_fitzpatrick": "Type I" | "Type II" | "Type III" | "Type IV" | "Type V" | "Type VI",
  "eye_shape": "Almond" | "Round" | "Hooded" | "Monolid" | "Upturned" | "Downturned",
  "jaw_definition": "Strong/Chiseled" | "Soft/Rounded" | "Medium",
  "cheekbone_prominence": "High/Defined" | "Low/Flat" | "Medium",
  "eye_color": "Brown" | "Black" | "Blue" | "Green" | "Hazel" | "Grey",
  "hair_color": "Black" | "Dark Brown" | "Light Brown" | "Blonde" | "Grey/White" | "Red",
  "confidence": 0.0 to 1.0,
  "neckline_recommendations": ["style 1", "style 2", "style 3"],
  "avoid_necklines": ["style 1", "style 2"],
  "color_palette_hex": ["#hex1", "#hex2", "#hex3", "#hex4", "#hex5"],
  "styling_notes": "A sophisticated sentence on facial symmetry and style direction."
}

Rules:
1. Be clinical. Analyze geometric bone structure, not just features.
2. Skin tone must be relative to global standards.
3. If the image is blurry, decrease confidence. 
4. No conversational filler, ONLY JSON.
"""


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────

def _pil_to_base64(img: "Image.Image") -> str:
    """Convert PIL Image to base64 for Ollama."""
    if img is None:
        return ""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _extract_json(text: str) -> Optional[dict]:
    """Extract JSON from LLM response with fallback regex.
    
    This function extracts JSON from the VLM response and filters
    to only known fields in FaceAnalysis to prevent TypeErrors.
    """
    # Get valid field names from FaceAnalysis dataclass
    valid_fields = {
        'gender', 'face_shape', 'skin_tone', 'undertone', 'skin_tone_fitzpatrick',
        'hair', 'eyebrows', 'eyes', 'nose', 'lips', 'beard', 'head_pose',
        'confidence', 'distinct_features', 'source', 'eye_shape', 'jaw_definition',
        'forehead_width', 'cheekbone_prominence', 'neckline_recommendations',
        'avoid_necklines', 'color_palette', 'avoid_colors', 'earring_styles', 'styling_notes'
    }
    
    # Try direct JSON parse first
    try:
        data = json.loads(text)
        # Filter to only known fields
        return {k: v for k, v in data.items() if k in valid_fields}
    except json.JSONDecodeError:
        pass
    
    # Try to find JSON in braces
    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            # Filter to only known fields
            return {k: v for k, v in data.items() if k in valid_fields}
        except json.JSONDecodeError:
            pass
    
    # Fallback: extract fields individually with regex
    result = {}
    patterns = {
        'gender': r'"gender"\s*:\s*"([^"]+)"',
        'face_shape': r'"face_shape"\s*:\s*"([^"]+)"',
        'skin_tone': r'"skin_tone"\s*:\s*"([^"]+)"',
        'undertone': r'"undertone"\s*:\s*"([^"]+)"',
        'skin_tone_fitzpatrick': r'"skin_tone_fitzpatrick"\s*:\s*"([^"]+)"',
        'hair': r'"hair"\s*:\s*"([^"]+)"',
        'eyebrows': r'"eyebrows"\s*:\s*"([^"]+)"',
        'eyes': r'"eyes"\s*:\s*"([^"]+)"',
        'nose': r'"nose"\s*:\s*"([^"]+)"',
        'lips': r'"lips"\s*:\s*"([^"]+)"',
        'beard': r'"beard"\s*:\s*"([^"]+)"',
        'head_pose': r'"head_pose"\s*:\s*"([^"]+)"',
        'confidence': r'"confidence"\s*:\s*([0-9.]+)',
    }
    
    for field, pattern in patterns.items():
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            result[field] = m.group(1)
    
    # Extract distinct_features list
    features_match = re.search(r'"distinct_features"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if features_match:
        features = re.findall(r'"([^"]+)"', features_match.group(1))
        result['distinct_features'] = features
    
    # Filter to only known fields
    result = {k: v for k, v in result.items() if k in valid_fields}
    
    return result if result else None


# ─────────────────────────────────────────────
# Face Analyzer
# ─────────────────────────────────────────────

class FaceAnalyzer:
    """
    Analyzes face images using LLaVA 7B via Ollama.
    
    Usage:
        analyzer = FaceAnalyzer()
        result = analyzer.analyze(face_image)  # PIL Image or path
        print(result.face_shape, result.skin_tone)
    """
    
    MODEL = "llava:7b"
    
    def __init__(self, model: str = None):
        self.model = model or self.MODEL
        self._client = ollama if ollama else None
        
        if MOCK_MODE:
            logger.info("FaceAnalyzer running in MOCK_MODE")
        elif self._client is None:
            logger.warning("Ollama not available - FaceAnalyzer will use mock")
    
    def analyze(self, image_source) -> FaceAnalysis:
        """
        Analyze a face image and return structured FaceAnalysis.
        
        Parameters
        ----------
        image_source : PIL.Image | str | bytes
            Face crop image or path to image file
            
        Returns
        -------
        FaceAnalysis
            Structured analysis results
        """
        # Mock mode for testing
        if MOCK_MODE:
            return self._mock_analyze()
        
        if self._client is None:
            logger.warning("Ollama not available, returning fallback analysis")
            return self._fallback_analyze()
        
        try:
            # Load image
            if isinstance(image_source, str):
                img = Image.open(image_source)
            elif isinstance(image_source, bytes):
                img = Image.open(io.BytesIO(image_source))
            elif Image and isinstance(image_source, Image.Image):
                img = image_source
            else:
                raise TypeError(f"Unsupported image type: {type(image_source)}")
            
            # Convert to base64
            img_b64 = _pil_to_base64(img)
            
            logger.info(f"Analyzing face with {self.model}...")
            
            # Call Ollama with vision model
            response = self._client.chat(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": FACE_ANALYSIS_PROMPT,
                    "images": [img_b64]
                }],
                options={
                    "temperature": 0.2,
                    "top_p": 0.9,
                }
            )
            
            # Extract and parse response
            response_text = response['message']['content']
            parsed = _extract_json(response_text)
            
            if parsed:
                return FaceAnalysis(**{k: v for k, v in parsed.items() 
                                      if k in FaceAnalysis.__dataclass_fields__})
            else:
                logger.warning("Failed to parse LLM response, returning fallback")
                return self._fallback_analyze()
                
        except Exception as e:
            logger.warning(f"Face analysis failed: {e}, returning fallback analysis")
            return self._fallback_analyze()
    
    def _fallback_analyze(self) -> FaceAnalysis:
        """Return fallback analysis when Ollama is unreachable."""
        logger.warning("Using fallback analysis for face")
        return FaceAnalysis(
            face_shape="Oval",
            skin_tone="Wheatish/Medium",
            undertone="Warm",
            skin_tone_fitzpatrick="III-IV",
            confidence={"overall": 0.0, "face_shape": 0.0, "skin_tone": 0.0},
            source="fallback",
            gender="female",
            hair="black straight",
            eyebrows="medium",
            eyes="brown",
            nose="straight",
            lips="pink",
            beard="none",
            head_pose="neutral",
            distinct_features=[],
            # Additional fallback fields for downstream code
            neckline_recommendations=["V-neck", "Scoop neck", "Square neck"],
            avoid_necklines=["Turtleneck", "Crew neck"],
            color_palette=["#E2725B", "#228B22", "#F7E7CE", "#0047AB", "#800020"],
            avoid_colors=["#F5F5DC", "#FFFACD", "#F0FFF0"],
            earring_styles=["Hoops", "Drop earrings", "Studs"],
            styling_notes="Fallback analysis — Ollama offline. Using default recommendations.",
        )

    def _mock_analyze(self) -> FaceAnalysis:
        """Return mock analysis for testing without Ollama."""
        return FaceAnalysis(
            gender="female",
            face_shape="oval",
            skin_tone="Fitzpatrick III",
            hair="long black straight hair",
            eyebrows="arched dark",
            eyes="brown almond shaped",
            nose="straight medium",
            lips="pink medium",
            beard="none",
            head_pose="neutral",
            distinct_features=["clear skin", "symmetrical face"],
            confidence={"overall": 0.7}
        )


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python face_analyzer.py <image_path>")
        sys.exit(1)
    
    analyzer = FaceAnalyzer()
    result = analyzer.analyze(sys.argv[1])
    
    print("Face Analysis Result:")
    print(json.dumps(result.to_dict(), indent=2))
