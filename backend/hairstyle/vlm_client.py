"""
hairstyle/vlm_client.py
-----------------------
Calls local Ollama LLaVA model to extract 11 structured facial features
specifically for hairstyle recommendation — separate from the fashion
face_analyzer which returns JSON for necklines/colors.

This module extracts:
  Gender, Face shape, Skin tone, Hair, Eyebrows, Eyes, Nose, Lips,
  Beard, Head pose, Distinct features
as a single structured line for downstream hairstyle recommendation.
"""

import requests
import base64
import logging

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llava:7b"

PROMPT = """
You are a facial analysis expert.

Describe the face in the image using EXACTLY the following 11 fields in order:

1. Gender
2. Face shape
3. Skin tone
4. Hair (color + texture + length)
5. Eyebrows
6. Eyes
7. Nose
8. Lips
9. Beard (type + approximate length)
10. Head pose
11. Distinct facial structure

Output format (ONE line only):
Gender: <value>, Face shape: <value>, Skin tone: <value>, Hair: <value>, Eyebrows: <value>, Eyes: <value>, Nose: <value>, Lips: <value>, Beard: <value>, Head pose: <value>, Distinct features: <value>.

Rules:
- Output ONE line only. No extra text, no explanation.
- Use comma-separated key: value pairs.
- If unsure, choose the closest valid option.

Allowed values:
Gender: male, female
Face shape: oval, square, oblong, round
Skin tone: light, light-medium, medium, medium-dark, dark
Hair: <color> <texture> <length>  (e.g. black straight short)
  color: black, brown, blonde, red, gray
  texture: straight, wavy, curly
  length: short, medium, long
Eyebrows: thin, medium, thick
Eyes: black, brown, blue, green, hazel, gray
Nose: straight, narrow, wide
Lips: thin, medium, full
Beard: none, stubble (1-3mm), short beard (5-10mm), medium beard (10-20mm), full beard (>20mm)
Head pose: front, left, right, slight angle, tilted
Distinct features: short descriptive phrase

IMPORTANT: Return ONLY the formatted line. Nothing else.
"""


def call_hairstyle_vlm(image_bytes: bytes) -> str:
    """
    Send face crop to LLaVA and get structured hairstyle-oriented facial features.
    Returns the raw VLM response string.
    Raises ConnectionError / TimeoutError on Ollama issues.
    """
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": [image_base64],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 250,
            "top_p": 0.9,
        },
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "").strip()

    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Cannot connect to Ollama. Ensure it is running:\n"
            "  ollama serve\n"
            "And LLaVA is pulled:\n"
            "  ollama pull llava:7b"
        )
    except requests.exceptions.Timeout:
        raise TimeoutError("Ollama VLM request timed out (>120s).")
    except Exception as e:
        logger.error(f"Hairstyle VLM call failed: {e}")
        raise
