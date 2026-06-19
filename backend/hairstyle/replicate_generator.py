"""
hairstyle/replicate_generator.py
---------------------------------
Generates hairstyle images using Replicate's flux-2-pro model.
Identity-preserving: only modifies hair, keeps face identical.
"""

import os
import io
import logging
import requests
from PIL import Image
from replicate import Client

logger = logging.getLogger(__name__)


def _get_client() -> Client:
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        raise EnvironmentError(
            "REPLICATE_API_TOKEN is not set.\n\n"
            "Set it before running:\n"
            "  Linux/macOS:  export REPLICATE_API_TOKEN=r8_xxxx\n"
            "  Windows PS:   $env:REPLICATE_API_TOKEN='r8_xxxx'\n"
            "  Windows CMD:  set REPLICATE_API_TOKEN=r8_xxxx\n\n"
            "Get your token at: https://replicate.com/account/api-tokens"
        )
    return Client(api_token=token)


def _build_prompt(hairstyle_prompt: str, features: dict) -> str:
    gender     = features.get("Gender", "person")
    skin       = features.get("Skin tone", "")
    face_shape = features.get("Face shape", "")
    return (
        f"A photorealistic portrait of the same {skin} {gender} with "
        f"{face_shape} face shape, now styled with {hairstyle_prompt}. "
        "Preserve the exact same face, skin tone, eyes, nose, lips, and all "
        "facial features. Only change the hairstyle. "
        "Natural studio lighting. High resolution."
    )


def generate_hairstyle_image(
    image: Image.Image,
    hairstyle_prompt: str,
    features: dict,
) -> Image.Image:
    """
    Generate a hairstyle-transformed portrait using flux-2-pro.

    Args:
        image:             Original PIL portrait image
        hairstyle_prompt:  Short hairstyle description from recommender
        features:          Parsed facial features dict

    Returns:
        PIL Image with new hairstyle applied
    """
    client = _get_client()

    # Convert to PNG bytes for upload
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    buffered.seek(0)

    prompt = _build_prompt(hairstyle_prompt, features)
    logger.info(f"[HairstyleGen] Prompt: {prompt}")

    output = client.run(
        "black-forest-labs/flux-2-pro",
        input={
            "prompt":         prompt,
            "input_images":   [buffered],
            "aspect_ratio":   "1:1",
            "output_format":  "webp",
            "output_quality": 90,
            "safety_tolerance": 2,
        },
    )

    return _parse_output(output)


def _parse_output(output) -> Image.Image:
    """Handle FileOutput, URL string, or list from Replicate."""

    if isinstance(output, list):
        if not output:
            raise RuntimeError("Replicate returned empty output list.")
        output = output[0]

    # FileOutput object — read bytes directly
    if hasattr(output, "read"):
        data = output.read()
        if isinstance(data, str) and data.startswith("http"):
            resp = requests.get(data, timeout=60)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        return Image.open(io.BytesIO(data)).convert("RGB")

    # Plain URL string
    if isinstance(output, str) and output.startswith("http"):
        resp = requests.get(output, timeout=60)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")

    # Object with .url attribute
    if hasattr(output, "url"):
        resp = requests.get(output.url, timeout=60)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")

    raise RuntimeError(f"Unrecognised Replicate output type: {type(output)} — {output}")
