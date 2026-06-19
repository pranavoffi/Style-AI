"""
backend/sd/tryon.py
-------------------
Virtual Try-On using Replicate flux-2-pro.

Replaces the previous SD/IDM-VTON implementation.
flux-2-pro is an image-to-image model that takes the user's photo
and a text prompt to apply outfit transformations with identity preservation.

No local GPU required — runs on Replicate's cloud infrastructure.
"""

from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import requests
from PIL import Image, ImageDraw, ImageFont
from replicate import Client

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

# Category → garment color for synthetic garment preview image
CATEGORY_COLOR = {
    "kurta":     (180, 120, 200),
    "saree":     (220, 80,  80),
    "lehenga":   (200, 60,  120),
    "dress":     (80,  140, 200),
    "pants":     (60,  80,  140),
    "jeans":     (70,  90,  160),
    "skirt":     (200, 160, 80),
    "top":       (100, 200, 150),
    "blouse":    (220, 120, 100),
    "jacket":    (80,  80,  80),
    "coat":      (60,  60,  60),
    "suit":      (40,  60,  100),
    "accessory": (200, 180, 100),
    "footwear":  (80,  60,  40),
    "bag":       (140, 100, 60),
    "default":   (160, 140, 180),
}

# Garment description per category used in prompt
CATEGORY_GARMENT_DESC = {
    "kurta":   "Indian kurta top, traditional ethnic wear",
    "saree":   "Indian saree, draped silk fabric",
    "lehenga": "lehenga skirt with embroidery",
    "dress":   "full length dress",
    "pants":   "wide leg palazzo pants",
    "jeans":   "straight leg denim jeans",
    "skirt":   "midi skirt",
    "top":     "casual fitted top",
    "blouse":  "fitted blouse",
    "jacket":  "structured jacket",
    "coat":    "long coat",
    "suit":    "formal suit",
}

# Body type → pose hint
BODY_POSE_HINT = {
    "hourglass":         "natural standing pose",
    "pear":              "straight standing pose, hands at sides",
    "rectangle":         "confident standing pose",
    "apple":             "relaxed standing pose",
    "inverted_triangle": "natural standing pose",
}

# Backward-compat constants used by flash_card.py
FACE_SHAPE_HAIRSTYLE = {
    "oval":     {"female": "loose wavy hair",     "male": "short textured hair"},
    "round":    {"female": "long straight hair",  "male": "short sides"},
    "square":   {"female": "soft curly hair",     "male": "quiff"},
    "heart":    {"female": "shoulder length bob", "male": "natural wave"},
    "oblong":   {"female": "voluminous curls",    "male": "medium length"},
    "diamond":  {"female": "side swept layers",   "male": "textured crop"},
}

CATEGORY_FULL_OUTFIT = {
    "kurta":   {"footwear": "mojaris",      "accessory": "jhumka earrings"},
    "saree":   {"footwear": "heels",        "accessory": "bindi"},
    "lehenga": {"footwear": "mojaris",      "accessory": "maang tikka"},
    "dress":   {"footwear": "heels",        "accessory": "necklace"},
    "pants":   {"footwear": "flats",        "accessory": "watch"},
    "jeans":   {"footwear": "sneakers",     "accessory": "belt"},
    "skirt":   {"footwear": "heels",        "accessory": "handbag"},
    "top":     {"footwear": "sandals",      "accessory": "earrings"},
    "blouse":  {"footwear": "heels",        "accessory": "necklace"},
    "jacket":  {"footwear": "boots",        "accessory": "scarf"},
    "coat":    {"footwear": "boots",        "accessory": "gloves"},
    "suit":    {"footwear": "dress shoes",  "accessory": "tie"},
}


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class TryOnPrompt:
    """Structured prompt built from all pipeline stages."""
    positive:        str
    negative:        str
    hairstyle:       str = ""
    stage1_physical: Dict = field(default_factory=dict)
    stage2_face:     Dict = field(default_factory=dict)
    stage3_chat:     Dict = field(default_factory=dict)
    stage6_product:  Dict = field(default_factory=dict)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_replicate_client() -> Client:
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        raise EnvironmentError(
            "REPLICATE_API_TOKEN is not set.\n"
            "  Windows PS:  $env:REPLICATE_API_TOKEN='r8_xxxx'\n"
            "  Linux/macOS: export REPLICATE_API_TOKEN=r8_xxxx"
        )
    return Client(api_token=token)


def _normalize_body_type(raw: str) -> str:
    if not raw:
        return ""
    s = raw.lower().split("/")[0].split("(")[0].strip()
    mapping = {
        "rectangle": "rectangle", "athletic":  "rectangle",
        "hourglass": "hourglass", "pear":      "pear",
        "triangle":  "pear",      "apple":     "apple",
        "round":     "apple",     "inverted":  "inverted_triangle",
        "petite":    "petite",    "plus":      "plus",
        "straight":  "rectangle",
    }
    for key, val in mapping.items():
        if key in s:
            return val
    return s


def _parse_replicate_output(output) -> Image.Image:
    """Handle FileOutput, URL string, or list from Replicate."""
    if isinstance(output, list):
        if not output:
            raise RuntimeError("Replicate returned empty output list.")
        output = output[0]

    if hasattr(output, "read"):
        data = output.read()
        if isinstance(data, str) and data.startswith("http"):
            resp = requests.get(data, timeout=60)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        return Image.open(io.BytesIO(data)).convert("RGB")

    if isinstance(output, str) and output.startswith("http"):
        resp = requests.get(output, timeout=60)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")

    if hasattr(output, "url"):
        resp = requests.get(output.url, timeout=60)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")

    raise RuntimeError(f"Unrecognised Replicate output type: {type(output)}")


# ── Prompt builder ─────────────────────────────────────────────────────────────

class PromptBuilder:
    """Builds flux-2-pro prompt from all pipeline stages."""

    @classmethod
    def build(cls, physical_profile, face_analysis, chat_entities: Dict, flash_card) -> TryOnPrompt:
        dbg_s1 = {}; dbg_s2 = {}; dbg_s3 = {}; dbg_s6 = {}
        hairstyle_used = ""
        parts     = []
        neg_parts = [
            "nude, nsfw, deformed, bad anatomy, extra limbs, "
            "blurry, watermark, low quality, cartoon, anime, "
            "missing feet, cropped body, headshot only, ugly"
        ]

        product_name = getattr(flash_card, "name",     "") or ""
        category     = (getattr(flash_card, "category", "") or "").lower()

        parts.append(f"person wearing {product_name}")
        dbg_s6["product"]  = product_name
        dbg_s6["category"] = category

        garment_desc = CATEGORY_GARMENT_DESC.get(category, "")
        if garment_desc:
            parts.append(garment_desc)
            dbg_s6["garment"] = garment_desc

        # Face / hairstyle
        face_shape = ""
        gender     = "female"
        skin_tone  = ""

        if face_analysis is not None:
            raw_shape  = getattr(face_analysis, "face_shape", "") or ""
            face_shape = raw_shape.lower().split()[0] if raw_shape else ""
            gender     = (getattr(face_analysis, "gender",    "female") or "female").lower()
            skin_tone  = (getattr(face_analysis, "skin_tone", "") or "").lower()

        HAIRSTYLE_MAP = {
            "oval":    {"female": "loose wavy hair",     "male": "short textured hair"},
            "round":   {"female": "long straight hair",  "male": "short sides"},
            "square":  {"female": "soft curly hair",     "male": "quiff"},
            "heart":   {"female": "shoulder length bob", "male": "natural wave"},
            "oblong":  {"female": "voluminous curls",    "male": "medium length"},
            "diamond": {"female": "side swept layers",   "male": "textured crop"},
        }
        gkey           = "female" if "female" in gender else "male"
        hairstyle_used = HAIRSTYLE_MAP.get(face_shape, {}).get(gkey, "natural hairstyle")
        parts.append(hairstyle_used)
        dbg_s2["hairstyle"] = hairstyle_used

        if skin_tone:
            parts.append(f"{skin_tone} skin")
            dbg_s2["skin_tone"] = skin_tone

        body_type = _normalize_body_type(getattr(physical_profile, "body_type", "") or "")
        if body_type:
            pose = BODY_POSE_HINT.get(body_type, "natural standing pose")
            parts.append(pose)
            dbg_s1["body_type"] = body_type
            dbg_s1["pose"]      = pose

        occasion = chat_entities.get("occasion", "") or ""
        if occasion:
            parts.append(f"{occasion} setting")
            dbg_s3["occasion"] = occasion

        parts.append(
            "photorealistic, 8k, full body head to toe, "
            "sharp fabric detail, professional fashion photography, "
            "vogue editorial, perfect lighting"
        )

        return TryOnPrompt(
            positive        = ", ".join(filter(None, parts)),
            negative        = ", ".join(filter(None, neg_parts)),
            stage1_physical = dbg_s1,
            stage2_face     = dbg_s2,
            stage3_chat     = dbg_s3,
            stage6_product  = dbg_s6,
            hairstyle       = hairstyle_used,
        )


# ── Main TryOn class ───────────────────────────────────────────────────────────

class SDTryOn:
    """
    Virtual Try-On using Replicate flux-2-pro.

    Replaces the previous SD/IDM-VTON implementation.
    Requires REPLICATE_API_TOKEN environment variable.
    No local GPU needed.
    """

    def __init__(self):
        self._loaded     = True
        self._load_error = None
        logger.info("[SDTryOn] init | mode=Replicate flux-2-pro")

    def _load_model(self):
        pass  # API-based, no local model loading

    def generate(
        self,
        user_image:     Image.Image,
        prompt:         TryOnPrompt,
        strength:       float = 0.65,
        guidance_scale: float = 9.5,
        num_steps:      int   = 35,
    ) -> Image.Image:
        """
        Generate virtual try-on image using Replicate flux-2-pro.
        """
        client = _get_replicate_client()

        logger.info(f"[SDTryOn] Generating try-on | product: {prompt.stage6_product.get('product', '?')}")
        logger.info(f"[SDTryOn] Positive: {prompt.positive[:120]}")

        # Resize to standard portrait dimensions
        person_img = user_image.convert("RGB")
        if person_img.size != (768, 1024):
            person_img = person_img.resize((768, 1024), Image.LANCZOS)

        # Convert to PNG bytes
        buffered = io.BytesIO()
        person_img.save(buffered, format="PNG")
        buffered.seek(0)

        output = client.run(
            "black-forest-labs/flux-2-pro",
            input={
                "prompt":         prompt.positive,
                "input_images":   [buffered],   
                "aspect_ratio":   "3:4",
                "output_format":  "webp",
                "output_quality": 90,
                "safety_tolerance": 2,
            },
        )

        result = _parse_replicate_output(output)
        logger.info("[SDTryOn] ✅ Generation complete")
        return result

    def generate_from_session(
        self,
        session_state,
        flash_card,
        strength: float = 0.65,
    ):
        """
        Generate try-on from Streamlit session state.
        Returns (PIL Image, TryOnPrompt).
        """
        img_bytes = (
            session_state.get("uploaded_image")
            if hasattr(session_state, "get")
            else session_state.data.get("uploaded_image")
        )
        face_analysis    = session_state.get("face_analysis")
        physical_profile = session_state.get("physical_profile")
        chat_entities    = session_state.get("chat_entities") or {}

        logger.info(f"[SDTryOn] uploaded_image: {len(img_bytes) if img_bytes else 0} bytes")
        logger.info(f"[SDTryOn] product: {getattr(flash_card, 'name', '?')} | category={getattr(flash_card, 'category', '?')}")

        if not img_bytes:
            raise ValueError("No user image found. Please upload your photo in Stage 1.")

        user_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        prompt = PromptBuilder.build(
            physical_profile = physical_profile,
            face_analysis    = face_analysis,
            chat_entities    = chat_entities,
            flash_card       = flash_card,
        )

        logger.info("=" * 60)
        logger.info(f"[SDTryOn] POSITIVE: {prompt.positive}")
        logger.info(f"[SDTryOn] HAIRSTYLE: {prompt.hairstyle}")
        logger.info(f"[SDTryOn] PRODUCT: {prompt.stage6_product}")
        logger.info("=" * 60)

        result = self.generate(user_image=user_image, prompt=prompt, strength=strength)
        return result, prompt


def verify_tryon_setup() -> dict:
    """Check if the Replicate try-on setup is ready."""
    token_found = bool(os.getenv("REPLICATE_API_TOKEN"))

    reachable = False
    try:
        r = requests.get("https://replicate.com", timeout=5)
        reachable = r.status_code == 200
    except Exception:
        pass

    return {
        "mode":              "Replicate flux-2-pro",
        "replicate_token":   token_found,
        "replicate_reachable": reachable,
        "local_gpu_needed":  False,
    }

