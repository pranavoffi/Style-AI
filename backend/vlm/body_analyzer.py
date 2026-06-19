"""
body_analyzer.py
----------------
Stage 2b — Body Analyzer using Gemma 3 via Ollama.

Analyzes body features from a full-body image and extracts
structured attributes for fashion recommendations.

Dependencies:
    pip install ollama Pillow

Usage:
    analyzer = BodyAnalyzer()
    result = analyzer.analyze(body_pil_image)
    # result.body_type, result.silhouette, result.height_estimate, etc.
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
class BodyAnalysis:
    """Structured output from body analysis."""
    gender_presentation: str = "unknown"  # masculine/feminine/androgynous
    body_type: str = "unknown"            # hourglass/pear/apple/rectangle/inverted_triangle
    silhouette: str = "unknown"           # balanced/top_heavy/bottom_heavy/straight/curvy
    height_estimate: str = "unknown"       # petite/average/tall
    shoulders: str = "unknown"
    chest_bust: str = "unknown"
    waist_definition: str = "unknown"      # defined/moderate/straight
    hips: str = "unknown"                  # narrow/average/wide
    legs: str = "unknown"                  # short_legs/balanced/long_legs
    posture: str = "unknown"
    outfit: str = "unknown"
    distinct_features: List[str] = field(default_factory=list)
    confidence: dict = field(default_factory=dict)
    source: str = "ollama"  # ollama or fallback
    
    # Additional fields for fashion recommendations (from VLM response or fallback)
    shoulder_width: str = "Medium"
    waist_definition_alt: str = "Slightly Defined"
    hip_width: str = "Medium"
    leg_proportion: str = "Balanced"
    overall_silhouette: str = "Balanced"
    recommended_silhouettes: List[str] = field(default_factory=lambda: ["A-line", "Wrap", "Peplum", "Flared"])
    avoid_silhouettes: List[str] = field(default_factory=lambda: ["Boxy", "Straight tube", "Oversized"])
    recommended_cuts: List[str] = field(default_factory=lambda: ["Wrap dress", "Fit and flare", "Belted styles", "Peplum tops"])
    waist_emphasis: str = "Emphasize"
    best_necklines: List[str] = field(default_factory=lambda: ["V-neck", "Sweetheart", "Off-shoulder"])
    best_bottom_styles: List[str] = field(default_factory=lambda: ["A-line skirt", "Flared pants", "Wide-leg trousers"])
    styling_notes: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────
# Prompt Template - Industry Accurate
# ─────────────────────────────────────────────

BODY_ANALYSIS_PROMPT = """You are a master tailor and body proportion specialist. 
Analyze the provided full-body image to determine precise fashion industry attributes.

Return ONLY a valid JSON object with these exact keys:
{
  "body_type": "Hourglass" | "Pear" | "Apple" | "Rectangle" | "Inverted Triangle" | "Petite",
  "shoulder_width": "Broad" | "Average" | "Narrow",
  "waist_definition": "High" | "Medium" | "Low",
  "hip_width": "Wide" | "Average" | "Narrow",
  "height_estimate": "Petite (<5'3\")" | "Average (5'3\"-5'8\")" | "Tall (>5'8\")",
  "leg_proportion": "Long" | "Balanced" | "Short",
  "overall_silhouette": "Top-heavy" | "Bottom-heavy" | "Balanced" | "Linear",
  "confidence": 0.0 to 1.0,
  "recommended_cuts": ["cut 1", "cut 2", "cut 3"],
  "avoid_silhouettes": ["style 1", "style 2"],
  "waist_emphasis": "Needed" | "Optional" | "Avoid",
  "styling_notes": "A master-level sentence on balancing proportions."
}

Rules:
1. Analyze the silhouette's geometry (shoulder vs waist vs hip).
2. Consider vertical proportions (torso vs legs).
3. If the person is posing in a way that obscures their shape, lower the confidence.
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
    to only known fields in BodyAnalysis to prevent TypeErrors.
    """
    # Get valid field names from BodyAnalysis dataclass
    valid_fields = {
        'gender_presentation', 'body_type', 'silhouette', 'height_estimate',
        'shoulders', 'chest_bust', 'waist_definition', 'hips', 'legs', 'posture',
        'outfit', 'confidence', 'distinct_features', 'source', 'shoulder_width',
        'waist_definition_alt', 'hip_width', 'leg_proportion', 'overall_silhouette',
        'recommended_silhouettes', 'avoid_silhouettes', 'recommended_cuts',
        'waist_emphasis', 'best_necklines', 'best_bottom_styles', 'styling_notes'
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
        'gender_presentation': r'"gender_presentation"\s*:\s*"([^"]+)"',
        'body_type': r'"body_type"\s*:\s*"([^"]+)"',
        'silhouette': r'"silhouette"\s*:\s*"([^"]+)"',
        'height_estimate': r'"height_estimate"\s*:\s*"([^"]+)"',
        'shoulders': r'"shoulders"\s*:\s*"([^"]+)"',
        'chest_bust': r'"chest_bust"\s*:\s*"([^"]+)"',
        'waist_definition': r'"waist_definition"\s*:\s*"([^"]+)"',
        'hips': r'"hips"\s*:\s*"([^"]+)"',
        'legs': r'"legs"\s*:\s*"([^"]+)"',
        'posture': r'"posture"\s*:\s*"([^"]+)"',
        'outfit': r'"outfit"\s*:\s*"([^"]+)"',
        'source': r'"source"\s*:\s*"([^"]+)"',
    }
    
    for field, pattern in patterns.items():
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            result[field] = m.group(1)
    
    # Extract confidence as float (will be handled by dataclass defaults)
    conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    if conf_match:
        result['confidence'] = {"overall": float(conf_match.group(1))}
    
    # Extract distinct_features list
    features_match = re.search(r'"distinct_features"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if features_match:
        features = re.findall(r'"([^"]+)"', features_match.group(1))
        result['distinct_features'] = features
    
    # Filter to only known fields
    result = {k: v for k, v in result.items() if k in valid_fields}
    
    return result if result else None


# ─────────────────────────────────────────────
# Body Analyzer
# ─────────────────────────────────────────────

class BodyAnalyzer:
    """
    Analyzes body images using Gemma 3 via Ollama.
    
    Usage:
        analyzer = BodyAnalyzer()
        result = analyzer.analyze(body_image)  # PIL Image or path
        print(result.body_type, result.silhouette)
    """
    
    MODEL = "gemma3"
    
    def __init__(self, model: str = None):
        self.model = model or self.MODEL
        self._client = ollama if ollama else None
        
        if MOCK_MODE:
            logger.info("BodyAnalyzer running in MOCK_MODE")
        elif self._client is None:
            logger.warning("Ollama not available - BodyAnalyzer will use mock")
    
    def analyze(self, image_source) -> BodyAnalysis:
        """
        Analyze a body image and return structured BodyAnalysis.
        
        Parameters
        ----------
        image_source : PIL.Image | str | bytes
            Body crop image or path to image file
            
        Returns
        -------
        BodyAnalysis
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
            
            logger.info(f"Analyzing body with {self.model}...")
            
            # Call Ollama with vision model
            response = self._client.chat(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": BODY_ANALYSIS_PROMPT,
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
                return BodyAnalysis(**{k: v for k, v in parsed.items() 
                                      if k in BodyAnalysis.__dataclass_fields__})
            else:
                logger.warning("Failed to parse LLM response, returning fallback")
                return self._fallback_analyze()
                
        except Exception as e:
            logger.warning(f"Body analysis failed: {e}, returning fallback analysis")
            return self._fallback_analyze()
    
    def _fallback_analyze(self) -> BodyAnalysis:
        """Return fallback analysis when Ollama is unreachable."""
        logger.warning("Using fallback analysis for body")
        return BodyAnalysis(
            body_type="Rectangle/Athletic",
            silhouette="Balanced",
            height_estimate="Average (5'3\"-5'6\")",
            confidence={"overall": 0.0, "body_type": 0.0, "silhouette": 0.0},
            source="fallback",
            gender_presentation="feminine",
            shoulders="Medium",
            chest_bust="Medium",
            waist_definition="Slightly Defined",
            hips="Medium",
            legs="Balanced",
            posture="Straight",
            outfit="",
            distinct_features=[],
            # Additional fallback fields for downstream code (new fields added to dataclass)
            shoulder_width="Medium",
            waist_definition_alt="Slightly Defined",
            hip_width="Medium",
            leg_proportion="Balanced",
            overall_silhouette="Balanced",
            recommended_silhouettes=["A-line", "Wrap", "Peplum", "Flared"],
            avoid_silhouettes=["Boxy", "Straight tube", "Oversized"],
            recommended_cuts=["Wrap dress", "Fit and flare", "Belted styles", "Peplum tops"],
            waist_emphasis="Emphasize",
            best_necklines=["V-neck", "Sweetheart", "Off-shoulder"],
            best_bottom_styles=["A-line skirt", "Flared pants", "Wide-leg trousers"],
            styling_notes="Fallback analysis — Ollama offline. Using default recommendations.",
        )

    def _mock_analyze(self) -> BodyAnalysis:
        """Return mock analysis for testing without Ollama."""
        return BodyAnalysis(
            gender_presentation="feminine",
            body_type="hourglass",
            silhouette="curvy",
            height_estimate="average",
            shoulders="balanced medium width",
            chest_bust="medium bust",
            waist_definition="defined",
            hips="wide",
            legs="balanced",
            posture="straight",
            outfit="casual t-shirt and jeans",
            distinct_features=["hourglass figure", "defined waist"],
            confidence={"overall": 0.7}
        )


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python body_analyzer.py <image_path>")
        sys.exit(1)
    
    analyzer = BodyAnalyzer()
    result = analyzer.analyze(sys.argv[1])
    
    print("Body Analysis Result:")
    print(json.dumps(result.to_dict(), indent=2))
