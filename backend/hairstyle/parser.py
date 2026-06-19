"""
hairstyle/parser.py
-------------------
Parses the structured VLM output line into a clean dictionary.
Handles both 'Key: value, ...' format and positional fallback.
"""

import re
import logging

logger = logging.getLogger(__name__)

FIELD_KEYS = [
    "Gender", "Face shape", "Skin tone", "Hair",
    "Eyebrows", "Eyes", "Nose", "Lips",
    "Beard", "Head pose", "Distinct features",
]


def parse_hairstyle_vlm_output(output: str) -> dict:
    """
    Parse VLM output into a dict with all 11 hairstyle-analysis fields.
    Missing fields default to 'unknown'.
    """
    if not output:
        return {k: "unknown" for k in FIELD_KEYS}

    # Normalize
    output = output.strip().rstrip(".").strip()
    output = re.sub(r"\s+", " ", output)

    data = {}

    # Strategy 1: regex key:value matching
    key_pattern = "|".join(re.escape(k) for k in FIELD_KEYS)
    pattern = rf"({key_pattern}):\s*(.+?)(?=(?:{key_pattern}):|\Z)"
    matches = re.findall(pattern, output, flags=re.IGNORECASE)

    if matches:
        for key, value in matches:
            canonical = _normalize_key(key)
            data[canonical] = value.strip().rstrip(",").strip()

    # Strategy 2: positional fallback
    if len(data) < 6:
        logger.warning("Hairstyle key-value parsing < 6 fields, trying positional.")
        values = [v.strip() for v in output.split(",")]
        for i, key in enumerate(FIELD_KEYS):
            if i < len(values) and values[i]:
                data[key] = values[i]

    # Fill missing
    for key in FIELD_KEYS:
        if key not in data or not data[key]:
            data[key] = "unknown"

    return data


def _normalize_key(raw: str) -> str:
    for key in FIELD_KEYS:
        if key.lower() == raw.lower():
            return key
    return raw.strip()
