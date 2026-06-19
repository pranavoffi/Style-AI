"""
hairstyle/recommender.py
------------------------
Rule-based hairstyle recommendation engine.
Returns a ranked list of HairstyleRecommendation objects based on
face shape, gender, and hair texture extracted by the VLM.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class HairstyleRecommendation:
    name: str
    prompt_style: str    # Used verbatim in Replicate prompt
    reason: str
    rank: int


# ── Style pools ────────────────────────────────────────────────────────────

MALE_STYLES = {
    "oval": [
        HairstyleRecommendation("Textured Quiff",       "textured quiff with volume on top",          "Quiff elongates and frames an oval face perfectly.",          1),
        HairstyleRecommendation("Slick Back Undercut",  "slick back undercut with shaved sides",       "Classic masculine look for balanced proportions.",            2),
        HairstyleRecommendation("French Crop",          "French crop with short sides",                "Clean modern cut for any texture.",                           3),
        HairstyleRecommendation("Pompadour",            "pompadour with high volume",                  "Dramatic height and personality.",                            4),
    ],
    "round": [
        HairstyleRecommendation("High Fade Faux Hawk",  "faux hawk with high skin fade",               "Adds height to slim a round face.",                           1),
        HairstyleRecommendation("Spiky Top",            "spiky textured top with tapered sides",       "Vertical height creates an illusion of length.",              2),
        HairstyleRecommendation("Side Part Pompadour",  "side part pompadour with volume",             "Side parting breaks symmetry on round face.",                 3),
        HairstyleRecommendation("Crew Cut Fade",        "crew cut with skin fade",                     "Sharp clean look that slims the face.",                       4),
    ],
    "square": [
        HairstyleRecommendation("Side Part Slick",      "side part slick with medium length",          "Softens a strong jawline with diagonal flow.",                1),
        HairstyleRecommendation("Textured Crop",        "textured crop with soft fringe",              "Texture on top balances the sharp jaw.",                      2),
        HairstyleRecommendation("Long Fringe Undercut", "long fringe undercut with swept fringe",      "Flowing fringe counterbalances angular features.",            3),
        HairstyleRecommendation("Buzz Cut",             "buzz cut with slight taper",                  "Minimalist style highlighting strong bone structure.",         4),
    ],
    "oblong": [
        HairstyleRecommendation("Wavy Medium",          "wavy medium length with side part",           "Width on sides balances a long face.",                        1),
        HairstyleRecommendation("Curtains",             "curtain hair with center part",               "Classic curtains add width and frame the face.",              2),
        HairstyleRecommendation("Messy Textured Top",   "messy textured top with natural movement",    "Volume on sides rather than top suits oblong face.",          3),
        HairstyleRecommendation("Afro Fade",            "afro fade with rounded top",                  "Round shape on top balances facial length.",                  4),
    ],
}

FEMALE_STYLES = {
    "oval": [
        HairstyleRecommendation("Beach Waves",          "beach waves with loose curls",                "Effortless waves work perfectly with oval face.",             1),
        HairstyleRecommendation("Blunt Bob",            "blunt bob with straight ends",                "Chic and structured framing for an oval face.",               2),
        HairstyleRecommendation("Long Layers",          "long layered hair with soft waves",           "Layers add movement and dimension.",                          3),
        HairstyleRecommendation("Pixie Cut",            "modern pixie cut with texture",               "Bold pixie flatters balanced proportions.",                   4),
    ],
    "round": [
        HairstyleRecommendation("High Bun",             "high bun with voluminous crown",              "Height slims a round face.",                                  1),
        HairstyleRecommendation("Long Straight",        "long straight hair with center part",         "Vertical lines lengthen a round face.",                       2),
        HairstyleRecommendation("Side Swept Layers",    "side swept layered hair",                     "Angled layers create elongation.",                            3),
        HairstyleRecommendation("Wavy Lob",             "long bob with soft waves",                    "Waves below chin create a slimming effect.",                  4),
    ],
    "square": [
        HairstyleRecommendation("Soft Curls",           "soft curly hair with natural bounce",         "Soft curves counterbalance angular jaw.",                     1),
        HairstyleRecommendation("Side Part Long",       "long hair with deep side part",               "Side part breaks harsh symmetry.",                            2),
        HairstyleRecommendation("Layered Bob",          "layered bob with soft ends",                  "Layers add softness to strong features.",                     3),
        HairstyleRecommendation("Wispy Bangs",          "hair with wispy curtain bangs",               "Bangs soften a prominent forehead.",                          4),
    ],
    "oblong": [
        HairstyleRecommendation("Voluminous Curls",     "voluminous curly hair with width",            "Width adds balance to a long face.",                          1),
        HairstyleRecommendation("Blunt Bangs Bob",      "bob with blunt bangs",                        "Bangs visually reduce face length.",                          2),
        HairstyleRecommendation("Shoulder Waves",       "shoulder length wavy hair",                   "Volume on sides balances facial length.",                     3),
        HairstyleRecommendation("Shaggy Layers",        "shaggy layered hair with texture",            "Shag cut adds width and personality.",                        4),
    ],
}


def recommend_hairstyles(features: dict) -> List[HairstyleRecommendation]:
    """
    Return ranked hairstyle recommendations from parsed facial features.
    Considers gender, face shape, and hair texture.
    """
    gender = features.get("Gender", "male").lower()
    face_shape = features.get("Face shape", "oval").lower()
    hair = features.get("Hair", "").lower()

    pool = FEMALE_STYLES if ("female" in gender or "woman" in gender) else MALE_STYLES

    styles = pool.get(face_shape) or pool.get("oval", [])

    # Boost curly-friendly styles if curly hair detected
    if "curly" in hair or "wavy" in hair:
        styles = _boost_curly(styles)

    return styles


def _boost_curly(styles: List[HairstyleRecommendation]) -> List[HairstyleRecommendation]:
    curly_kw = ["wave", "curl", "afro", "natural", "messy", "textured", "wavy"]
    hi, lo = [], []
    for s in styles:
        if any(kw in s.prompt_style.lower() for kw in curly_kw):
            hi.append(s)
        else:
            lo.append(s)
    ranked = hi + lo
    for i, s in enumerate(ranked):
        s.rank = i + 1
    return ranked
