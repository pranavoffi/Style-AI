"""
chat_engine.py
-------------
Stage 3 — Advanced Conversational LLM Engine using Llama 3.1 via Ollama.

Handles the conversation flow to gather user preferences for fashion
recommendations. Uses streaming for real-time typewriter effect.

Features:
- Natural multi-turn conversation (no hard turn limits)
- Extracts multiple preferences from a single message
- Never re-asks answered questions
- Works fully offline with rule-based NLU
- Streams responses when Ollama is available
- Backward compatible with existing app.py usage

Dependencies:
    pip install ollama

Usage:
    engine = ChatEngine(physical_profile)
    
    # Stream responses
    for chunk in engine.stream_response("I'm going to a wedding"):
        print(chunk, end="", flush=True)
    
    # Get final preferences
    prefs = engine.get_user_preferences()
"""

import json
import re
import os
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Generator, Callable

# Check for mock mode
MOCK_MODE = os.environ.get("MOCK_MODE", "0") == "1"

try:
    import ollama
except ImportError:
    ollama = None

from backend.vlm.physical_profile import PhysicalProfile

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Classes (UNCHANGED)
# ─────────────────────────────────────────────

@dataclass
class ConversationTurn:
    """Single turn in the conversation."""
    turn_number: int
    user_message: str
    bot_message: str
    extracted_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UserPreference:
    """Final user preferences for recommendations."""
    occasion: str = ""
    style: str = ""  # casual/formal/ethnic/western/fusion
    budget_range: str = ""  # under_500/500_2000/2000_5000/5000_plus
    preferred_colors: List[str] = field(default_factory=list)
    brand_preference: str = ""  # Zara/H&M/Myntra/Unbranded/No preference
    session_id: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# ─────────────────────────────────────────────
# Conversation Flow Manager (EXISTING + NEW METHODS)
# ─────────────────────────────────────────────

class ConversationFlow:
    """
    Manages the multi-turn conversation flow.
    
    Turn structure:
    1. Greet + mention profile detected + ask occasion
    2. Ask style preference
    3. Ask budget range
    4. Ask color preference
    5. Ask brand preference
    6. Confirm and output UserPreference JSON
    """
    
    GREETING_TEMPLATE = """Hello! I've analyzed your photo and detected:
- Face shape: {face_shape}
- Body type: {body_type}
- Skin tone: {skin_tone}

I'll help you find the perfect outfits! Let me ask a few questions.

**What occasion are you shopping for?** (wedding, casual, office, party, festive, beach, sport, date, college, formal)
"""

    OCCASION_ASKED = "What style do you prefer? (casual/formal/ethnic/western/fusion)"
    
    STYLE_ASKED = "What's your budget range? (under ₹500 / ₹500-2000 / ₹2000-5000 / ₹5000+)"
    
    BUDGET_ASKED = "Great! Based on your {skin_tone} skin tone, I'd recommend: {color_suggestions}. Any color preferences?"
    
    COLOR_ASKED = "Any brand preference? (Zara/H&M/Myntra/Unbranded/No preference)"
    
    BRAND_ASKED = "Let me confirm your preferences:"

    @classmethod
    def get_turn_prompt(cls, turn: int, profile: PhysicalProfile, user_input: str = "") -> str:
        """Get prompt for the current turn."""
        
        if turn == 1:
            return cls.GREETING_TEMPLATE.format(
                face_shape=profile.face_shape,
                body_type=profile.body_type,
                skin_tone=profile.skin_tone,
            )
        
        elif turn == 2:
            return cls.OCCASION_ASKED
        
        elif turn == 3:
            return cls.STYLE_ASKED
        
        elif turn == 4:
            colors = profile.fashion_notes.get("recommended_colors", ["neutrals"])
            color_str = ", ".join(colors[:3])
            return cls.BUDGET_ASKED.format(
                skin_tone=profile.skin_tone,
                color_suggestions=color_str,
            )
        
        elif turn == 5:
            return cls.COLOR_ASKED
        
        elif turn == 6:
            return cls.BRAND_ASKED
        
        return "Thank you! Let me generate your recommendations."
    
    @classmethod
    def extract_occasion(cls, text: str) -> Optional[str]:
        """Extract occasion from user text with typo handling."""
        occasions_map = {
            "wedding":    ["wedding","shaadi","marriage","bride","nikah","reception","engagement"],
            "casual":     ["casual","everyday","daily","normal","regular","weekend","brunch","outing","hang","chill"],
            "office":     ["office","work","corporate","professional","job","meeting","interview","business"],
            "party":      ["party","night out","cocktail","club","birthday","celebration","event","bash","gala"],
            "festive":    ["festive","diwali","eid","puja","navratri","festival","pooja","holi","celebration"],
            "date":       ["date","romantic","dinner","anniversary","special evening","date night",
                           "date tonight","tonight","going out with","special someone",
                           "night out","dinner date","candle","fancy dinner"],
            "beach":      ["beach","resort","vacation","holiday","travel","trip","goa","pool"],
            "college":    ["college","university","campus","class","lecture","school","uni"],
            "formal":     ["formal","gala","ceremony","graduation","award","black tie"],
            "mehendi":    ["mehendi","haldi","sangeet","pre-wedding","bachelorette"],
            "sport":      ["sport","gym","workout","exercise","yoga","running","athletic"],
        }
        
        # Check for common typos
        typo_map = {
            "data":   "date",
            "weeding":"wedding",
            "partie": "party",
            "collage":"college",
            "ofice":  "office",
            "festiv": "festive",
        }
        
        text_lower = text.lower()
        
        # First check for typos and try to correct
        for typo, correct in typo_map.items():
            if typo in text_lower:
                # Replace typo in text for further matching
                text_lower = text_lower.replace(typo, correct)
        
        # Check for "tonight" as date/party signal
        if "tonight" in text_lower and any(w in text_lower for w in ["date", "dress", "look", "outfit", "wear", "going", "special"]):
            return "date"
        
        # Now check all occasions
        for occasion, keywords in occasions_map.items():
            if any(kw in text_lower for kw in keywords):
                return occasion
        
        return None
    
    @classmethod
    def extract_style(cls, text: str) -> Optional[str]:
        """Extract style preference from text."""
        styles = ["casual", "formal", "ethnic", "western", "fusion"]
        text_lower = text.lower()
        for style in styles:
            if style in text_lower:
                return style
        return None
    
    @classmethod
    def extract_budget(cls, text: str) -> Optional[str]:
        """
        Enhanced budget extraction — handles natural language budget mentions.
        """
        text_lower = text.lower()
        
        # Extract numbers from text
        numbers = re.findall(r'\d[\d,]*', text.replace(',', ''))
        amounts = [int(n) for n in numbers if n.isdigit() and int(n) > 0]
        
        # Check largest mentioned amount
        if amounts:
            max_amt = max(amounts)
            if max_amt >= 5000:
                return "5000_plus"
            elif max_amt >= 2000:
                return "2000_5000"
            elif max_amt >= 500:
                return "500_2000"
            elif max_amt > 0:
                return "under_500"
        
        # Natural language budget hints
        if any(w in text_lower for w in ["tight", "cheap", "low budget", "very low", "minimum", "broke"]):
            return "under_500"
        if any(w in text_lower for w in ["moderate", "medium", "mid", "reasonable", "affordable"]):
            return "500_2000"
        if any(w in text_lower for w in ["good", "decent", "comfortable", "flexible"]):
            return "2000_5000"
        if any(w in text_lower for w in ["high", "luxury", "premium", "expensive", "no limit", "unlimited", "any budget"]):
            return "5000_plus"
        
        return None
    
    @classmethod
    def extract_colors(cls, text: str) -> List[str]:
        """Extract color preferences from text."""
        colors = [
            "red", "blue", "green", "black", "white", "pink", "yellow",
            "orange", "purple", "brown", "beige", "grey", "navy", "maroon",
            "cream", "peach", "teal", "olive", "gold", "silver"
        ]
        text_lower = text.lower()
        found = [c for c in colors if c in text_lower]
        return found if found else []
    
    @classmethod
    def extract_brand(cls, text: str) -> Optional[str]:
        """Extract brand preference from text."""
        text_lower = text.lower()
        brands = {
            "zara": "Zara",
            "h&m": "H&M",
            "myntra": "Myntra",
            "unbranded": "Unbranded",
            "no preference": "No preference",
            "none": "No preference",
        }
        for key, brand in brands.items():
            if key in text_lower:
                return brand
        return None

    # ─────────────────────────────────────────
    # NEW METHODS FOR NATURAL CONVERSATION
    # ─────────────────────────────────────────

    @classmethod
    def extract_all_from_message(cls, text: str) -> dict:
        """
        Extract ALL possible preferences from a single user message.
        Returns a dict of whatever was found — empty dict if nothing found.
        This is the core NLU function for natural conversation.
        """
        found = {}
        
        occasion = cls.extract_occasion(text)
        if occasion:
            found["occasion"] = occasion
        
        style = cls.extract_style(text)
        if style:
            found["style"] = style
        
        budget = cls.extract_budget(text)
        if budget:
            found["budget_range"] = budget
        
        colors = cls.extract_colors(text)
        if colors:
            found["preferred_colors"] = colors
        
        brand = cls.extract_brand(text)
        if brand:
            found["brand_preference"] = brand
        
        return found

    @classmethod
    def is_affirmative(cls, text: str) -> bool:
        """Check if user is saying yes/ready/proceed."""
        aff = ["yes", "yeah", "yep", "sure", "ok", "okay", "go", "proceed", "show", "ready",
               "find", "get", "recommend", "let's go", "please", "fine", "alright", "absolutely"]
        text_lower = text.lower().strip()
        return any(w in text_lower for w in aff)

    @classmethod
    def is_skip(cls, text: str) -> bool:
        """Check if user wants to skip a question."""
        skip_words = ["skip", "doesn't matter", "don't care", "no preference",
                      "anything", "whatever", "any", "no specific", "not sure", "idk"]
        text_lower = text.lower()
        return any(w in text_lower for w in skip_words)

    @classmethod
    def detect_negative_styles(cls, text: str) -> List[str]:
        """Extract styles the user wants to avoid."""
        avoid_triggers = ["avoid", "don't want", "hate", "not", "without", "no ", "dislike", "never"]
        avoid_styles = [
            "bodycon", "tight", "synthetic", "polyester", "sleeveless", "short",
            "mini", "low cut", "backless", "strapless", "sheer", "transparent",
            "heavily embroidered", "too flashy", "very bright", "dark",
        ]
        text_lower = text.lower()
        if any(t in text_lower for t in avoid_triggers):
            found = [s for s in avoid_styles if s in text_lower]
            return found if found else []
        return []


# ─────────────────────────────────────────────
# Chat Engine (NEW IMPLEMENTATION)
# ─────────────────────────────────────────────

class ChatEngine:
    """
    Advanced conversational fashion recommendation engine.
    
    Features:
    - Natural multi-turn conversation (no hard turn limits)
    - Extracts multiple preferences from a single message
    - Never re-asks answered questions
    - Works fully offline with rule-based NLU
    - Streams responses when Ollama is available
    - Backward compatible with existing app.py usage
    
    Usage (unchanged from previous version):
        engine = ChatEngine(profile, session_id="abc")
        response = engine.process_message("I need a wedding outfit")
        prefs = engine.get_user_preferences()
    """
    
    MODEL = "llama3.1:8b"
    
    SYSTEM_PROMPT = """You are 'StyleAI', a charismatic, empathetic, and highly expert personal fashion stylist.
Your goal is to have a natural, human-like conversation with the user to discover their fashion preferences.

USER CONTEXT (Detected from their photo):
- Face: {face_shape}
- Body: {body_type}
- Skin: {skin_tone} ({undertone})
- Style Direction: {styling_notes}

CONVERSATION RULES:
1. BE CHARISMATIC: Use warm, professional, yet friendly language. Act like a stylist at a high-end boutique.
2. BUILD RAPPORT: Occasionally compliment their detected features (e.g., "With your clear jawline..." or "That body type is perfect for...").
3. BE NATURAL: Don't just ask questions from a list. React to what they say. Use interjections like "Oh, I love that!", "Excellent choice!", or "That makes perfect sense."
4. EXTRACT ENTITIES: You are looking for: Occasion, Style, Budget, Color, and Brand.
5. NO REPETITION: If they mention multiple things at once, acknowledge them all and move to the next missing piece.
6. SHOW, DON'T JUST ASK: Instead of "What is your budget?", say "Are we looking for some high-street finds or perhaps something more premium and luxury today?"

When you have enough info (Occasion, Style, Budget), say something like: "Perfect! I have a crystal clear vision for you. Let me find your perfect match!"
"""

    def __init__(
        self,
        profile,                    # PhysicalProfile object
        session_id: str = "",
        model: str = None,
    ):
        self.profile = profile
        self.session_id = session_id or "default"
        self.model = model or self.MODEL
        
        # Ollama client
        self._client = ollama if (ollama and not MOCK_MODE) else None
        
        # Conversation history — list of ConversationTurn
        self.conversation_history: List[ConversationTurn] = []
        
        # Preferences collected so far
        self._preferences = UserPreference(session_id=self.session_id)
        
        # Track which fields have been collected
        self._collected_fields: set = set()
        
        # Track which questions have been asked (to avoid repeating)
        self._asked_fields: set = set()
        
        # Turn counter (kept for backward compat but not used as hard limit)
        self.current_turn: int = 1
        
        # Whether the conversation is complete
        self._is_complete: bool = False
        
        # Negative style preferences
        self._negative_styles: List[str] = []
        
        # Safety: verify profile has required attributes
        self._verify_profile()
        
        if MOCK_MODE:
            logger.info("ChatEngine running in MOCK_MODE")
        elif self._client is None:
            logger.warning("Ollama unavailable — ChatEngine using offline NLU mode")
        else:
            logger.info(f"ChatEngine initialized with model: {self.model}")

    def get_system_prompt(self) -> str:
        """Construct the system message with current profile context."""
        notes = self._safe_fashion_notes()
        return self.SYSTEM_PROMPT.format(
            face_shape=self._safe_profile_get("face_shape", "Oval"),
            body_type=self._safe_profile_get("body_type", "Rectangle"),
            skin_tone=self._safe_profile_get("skin_tone", "Medium"),
            undertone=self._safe_profile_get("undertone", "Warm"),
            styling_notes=notes.get("styling_notes", "Explore versatile silhouettes.")
        )
    
    def _verify_profile(self):
        """
        Safely verify profile has required attributes.
        Sets safe defaults if any are missing.
        Never raises — always succeeds.
        """
        defaults = {
            "face_shape": "Oval",
            "body_type": "Rectangle",
            "skin_tone": "Medium",
            "undertone": "Warm",
            "silhouette": "Balanced",
            "height_estimate": "Average",
            "waist_definition": "Slightly Defined",
            "fashion_notes": {},
        }
        for attr, default in defaults.items():
            try:
                val = getattr(self.profile, attr, None)
                if val is None or val == "":
                    setattr(self.profile, attr, default)
            except Exception:
                try:
                    setattr(self.profile, attr, default)
                except Exception:
                    pass  # Profile is immutable — will use safe_profile_get()
    
    def _safe_profile_get(self, attr: str, default: str = "") -> str:
        """
        Safely get a profile attribute.
        Never raises. Returns default if attribute missing or None.
        """
        try:
            val = getattr(self.profile, attr, None)
            if val is None:
                return default
            if isinstance(val, list):
                return ", ".join(str(x) for x in val[:3])
            return str(val)
        except Exception:
            return default
    
    def _safe_fashion_notes(self) -> dict:
        """Safely get fashion_notes dict from profile."""
        try:
            notes = getattr(self.profile, "fashion_notes", None)
            if isinstance(notes, dict):
                return notes
            return {}
        except Exception:
            return {}

    def _get_gender_pronouns(self) -> dict:
        """
        Returns pronouns and address terms based on detected gender.
        Always returns a safe default if gender unknown.
        """
        gender = ""
        try:
            if hasattr(self.profile, "gender"):
                gender = str(getattr(self.profile, "gender", "")).lower()
            elif isinstance(self.profile, dict):
                gender = str(self.profile.get("gender", "")).lower()
        except Exception:
            gender = ""

        if "female" in gender or "woman" in gender or "girl" in gender:
            return {
                "address":    "gorgeous",
                "pronoun":    "you",
                "outfit_ref": "outfit",
                "look_ref":   "look",
                "style_adj":  "stunning",
                "emoji":      "👗",
            }
        elif "male" in gender or "man" in gender or "boy" in gender:
            return {
                "address":    "dapper",
                "pronoun":    "you",
                "outfit_ref": "outfit",
                "look_ref":   "look",
                "style_adj":  "sharp",
                "emoji":      "👔",
            }
        else:
            # Non-binary or not detected — gender-neutral
            return {
                "address":    "stylish",
                "pronoun":    "you",
                "outfit_ref": "outfit",
                "look_ref":   "look",
                "style_adj":  "amazing",
                "emoji":      "✨",
            }

    # ─────────────────────────────────────────
    # PUBLIC API — backward compatible
    # ─────────────────────────────────────────
    
    def process_message(self, user_message: str) -> str:
        """
        Process user message and return complete response string.
        Backward compatible — app.py can call this unchanged.
        """
        if not user_message or not isinstance(user_message, str):
            return self._ask_next_question()
        
        user_message = user_message.strip()
        if not user_message:
            return self._ask_next_question()
        
        # Extract all preferences from this message
        self._extract_and_update(user_message)
        
        # Generate response
        if self._client is not None:
            response = self._ollama_response(user_message)
        else:
            response = self._offline_response(user_message)
        
        # Ensure response is always a non-empty string
        if not response or not isinstance(response, str) or not response.strip():
            response = self._ask_next_question()
        
        # Record turn
        self.conversation_history.append(ConversationTurn(
            turn_number=self.current_turn,
            user_message=user_message,
            bot_message=response,
        ))
        self.current_turn += 1
        
        return response
    
    def stream_response(self, user_message: str) -> Generator[str, None, None]:
        """
        Stream response for real-time typewriter display.
        Backward compatible — app.py can call this unchanged.
        Falls back to character-by-character streaming of offline response.
        """
        if not user_message or not isinstance(user_message, str):
            response = self._ask_next_question()
            yield from self._stream_text(response)
            return
        
        user_message = user_message.strip()
        
        # Extract preferences first
        self._extract_and_update(user_message)
        
        if self._client is not None:
            # Real Ollama streaming
            yield from self._ollama_stream(user_message)
        else:
            # Offline: generate full response then stream character by character
            response = self._offline_response(user_message)
            if not response or not response.strip():
                response = self._ask_next_question()
            
            # Record turn
            self.conversation_history.append(ConversationTurn(
                turn_number=self.current_turn,
                user_message=user_message,
                bot_message=response,
            ))
            self.current_turn += 1
            
            yield from self._stream_text(response)
    
    def get_user_preferences(self) -> UserPreference:
        """
        Return final UserPreference object.
        Backward compatible — fills defaults for uncollected fields.
        """
        notes = self._safe_fashion_notes()
        
        if not self._preferences.occasion:
            self._preferences.occasion = "casual"
        if not self._preferences.style:
            self._preferences.style = "casual"
        if not self._preferences.budget_range:
            self._preferences.budget_range = "500_2000"
        if not self._preferences.preferred_colors:
            default_colors = notes.get("recommended_colors", ["neutral"])
            self._preferences.preferred_colors = default_colors[:3] if default_colors else ["neutral"]
        if not self._preferences.brand_preference:
            self._preferences.brand_preference = "No preference"
        
        return self._preferences
    
    def is_complete(self) -> bool:
        """Return True when all required fields are collected."""
        required = {"occasion", "style", "budget_range"}
        return required.issubset(self._collected_fields)
    
    def get_collected_fields(self) -> set:
        """Return set of field names collected so far."""
        return set(self._collected_fields)
    
    def get_missing_fields(self) -> List[str]:
        """Return list of required fields not yet collected."""
        required = {"occasion", "style", "budget_range"}
        return [f for f in required if f not in self._collected_fields]
    
    # ─────────────────────────────────────────
    # CORE NLU — Preference Extraction
    # ─────────────────────────────────────────
    
    def _extract_and_update(self, text: str):
        """
        Extract ALL preferences from user text in one pass.
        Update _preferences and _collected_fields.
        Never overwrites already-confirmed preferences.
        """
        extracted = ConversationFlow.extract_all_from_message(text)
        
        for field_name, value in extracted.items():
            if field_name not in self._collected_fields:
                # Set on preferences object
                if hasattr(self._preferences, field_name):
                    if field_name == "preferred_colors":
                        current = getattr(self._preferences, field_name, [])
                        if isinstance(value, list):
                            for c in value:
                                if c not in current:
                                    current.append(c)
                            setattr(self._preferences, field_name, current)
                        else:
                            setattr(self._preferences, field_name, [value])
                    else:
                        setattr(self._preferences, field_name, value)
                    self._collected_fields.add(field_name)
                    logger.debug(f"[ChatEngine] Collected: {field_name} = {value}")
        
        # Extract negative styles separately
        neg = ConversationFlow.detect_negative_styles(text)
        if neg:
            for n in neg:
                if n not in self._negative_styles:
                    self._negative_styles.append(n)
        
        # Check if user is affirmative or skipping — mark as complete
        if ConversationFlow.is_affirmative(text) and len(self._collected_fields) >= 2:
            self._is_complete = True
        
        if ConversationFlow.is_skip(text):
            # Mark the current pending question as skipped
            required = {"occasion", "style", "budget_range"}
            for f in required:
                if f not in self._collected_fields:
                    # Set a default and mark collected
                    defaults = {
                        "occasion": "casual",
                        "style": "casual",
                        "budget_range": "500_2000",
                    }
                    setattr(self._preferences, f, defaults.get(f, ""))
                    self._collected_fields.add(f)
                    logger.debug(f"[ChatEngine] Skipped with default: {f}")
                    break  # Only skip one field per skip signal
    
    # ─────────────────────────────────────────
    # OFFLINE RESPONSE GENERATION
    # ─────────────────────────────────────────
    
    def _offline_response(self, user_message: str) -> str:
        """
        Generate a natural, contextual response without Ollama.
        Uses collected fields to determine what to say next.
        Never loops or re-asks answered questions.
        """
        notes = self._safe_fashion_notes()
        missing = self.get_missing_fields()
        collected = self._collected_fields
        
        # ── If all required fields collected ──────────────
        if self.is_complete() or self._is_complete:
            return self._generate_summary_message()
        
        # ── Build acknowledgment of what was just said ───
        ack = self._build_acknowledgment(user_message)
        
        # ── Determine what to ask next ───────────────────
        next_question = self._ask_next_question()
        
        # ── Combine naturally ─────────────────────────────
        if ack and next_question:
            return f"{ack} {next_question}"
        elif next_question:
            return next_question
        else:
            return self._generate_summary_message()
    
    def _build_acknowledgment(self, user_message: str) -> str:
        """
        Build a natural acknowledgment of what the user just said.
        Makes conversation feel human, not robotic. Uses gender-aware language.
        """
        pronouns = self._get_gender_pronouns()
        emoji    = pronouns["emoji"]
        adj      = pronouns["style_adj"]
        
        msg_lower = user_message.lower()
        
        # Occasion acknowledgments
        if "occasion" in self._collected_fields:
            occ = self._preferences.occasion
            ack_map = {
                "wedding": [
                    f"A wedding — how exciting {emoji} You're going to look {adj}!",
                    f"Wedding styling is so special! Let's make sure you shine {emoji}",
                    f"Wedding outfits are my favourite to style! 👗",
                ],
                "office": [
                    f"Office chic {emoji} Professional yet {adj} — perfect combination!",
                    f"A polished office look — let's nail it {emoji}",
                    f"Smart thinking — office wear needs to be both professional and stylish. 💼",
                ],
                "party": [
                    f"Party time {emoji} Let's find something that turns heads!",
                    f"A party look — exciting! You're going to look {adj} {emoji}",
                    f"Great, let's find you a show-stopping party outfit! 🎊",
                ],
                "casual": [
                    f"Casual and comfortable {emoji} The best everyday vibe!",
                    f"Love it — casual can still be incredibly {adj} {emoji}",
                    f"Casual and comfortable — the perfect everyday vibe. ☕",
                ],
                "festive": [
                    f"Festive fashion is always so vibrant {emoji} Love it!",
                    f"A festive look — let's make it colourful and celebratory {emoji}",
                    f"Nothing beats a beautiful festive outfit! 🎆",
                ],
                "date": [
                    f"A date outfit {emoji} Let's make sure you look absolutely {adj}!",
                    f"How romantic! Let's style something perfect for your special evening {emoji}",
                    f"Date night! You deserve to feel incredible {emoji}",
                ],
                "beach": [
                    f"Beach vibes {emoji} Light, breezy, and {adj}!",
                    f"Perfect for the beach — let's think light fabrics and fun prints {emoji}",
                    f"Love a beach look! 🐚",
                ],
                "college": [
                    f"Campus style {emoji} Trendy, comfortable, and expressive!",
                    f"College fashion — effortlessly {adj} {emoji}",
                    f"Love a good college look! 🏫",
                ],
            }
            options = ack_map.get(occ, [f"Great — styling for **{occ}** {emoji}"])
            # Use turn number to pick deterministically (no randomness)
            return options[self.current_turn % len(options)]
        
        # Style acknowledgments
        if "style" in self._collected_fields and "occasion" not in self._asked_fields:
            style = self._preferences.style
            return f"Love your style preference — **{style}** looks are so versatile!"
        
        # Budget acknowledgments
        if "budget_range" in self._collected_fields:
            budget_map = {
                "under_500": "Budget-friendly picks coming right up!",
                "500_2000": "Great budget range — so many beautiful options!",
                "2000_5000": "Excellent budget — we can find some really stunning pieces!",
                "5000_plus": "Premium budget — let's find you something truly special! ✨",
            }
            return budget_map.get(self._preferences.budget_range, "Budget noted!")
        
        return ""
    
    def _ask_next_question(self) -> str:
        """
        Determine the single most important uncollected field and ask for it naturally.
        Never asks for fields already collected. Uses gender-aware language.
        """
        pronouns  = self._get_gender_pronouns()
        emoji     = pronouns["emoji"]
        missing   = self.get_missing_fields()
        
        if not missing:
            return self._generate_summary_message()
        
        next_field = missing[0]
        self._asked_fields.add(next_field)
        
        if next_field == "occasion":
            gender = ""
            try:
                gender = str(getattr(self.profile, "gender", "")).lower()
            except Exception:
                gender = ""
            
            if "male" in gender and "fe" not in gender:
                # Male-specific occasions
                return (
                    "What occasion are you dressing for?\n\n"
                    "💼 **Office** | 🎉 **Party** | ☕ **Casual** | "
                    "🪔 **Festive** | 💕 **Date** | 🏖️ **Beach** | "
                    "🎓 **College** | 🎭 **Formal** | 💍 **Wedding**"
                )
            else:
                return (
                    "What occasion are you shopping for?\n\n"
                    "👗 **Wedding** | 💼 **Office** | 🎉 **Party** | "
                    "☕ **Casual** | 🪔 **Festive** | 💕 **Date** | "
                    "🏖️ **Beach** | 🎓 **College** | 🎭 **Formal**"
                )
        
        elif next_field == "style":
            occ = self._preferences.occasion or "your occasion"
            gender    = ""
            try:
                gender = str(getattr(self.profile, "gender", "")).lower()
            except Exception:
                gender = ""
            
            if "male" in gender and "fe" not in gender:
                return (
                    f"For {occ}, what style do you prefer {emoji}\n\n"
                    "👔 **Formal** | 👕 **Casual** | 🎽 **Smart Casual** | "
                    "🥻 **Ethnic/Traditional** | 🌍 **Western**"
                )
            else:
                return (
                    f"For {occ}, what style resonates most with you?\n\n"
                    "🌸 **Ethnic** (sarees, kurtas, lehengas) | "
                    "👗 **Western** (dresses, tops, skirts) | "
                    "🔀 **Fusion** | 💼 **Formal** | ☕ **Casual**"
                )
        
        elif next_field == "budget_range":
            return (
                "What is your budget range?\n\n"
                "• 💚 **Under ₹500** — great finds!\n"
                "• 💛 **₹500 – ₹2,000** — popular range\n"
                "• 🧡 **₹2,000 – ₹5,000** — quality picks\n"
                "• 🔴 **₹5,000+** — premium choices"
            )
        
        # Optional fields
        if "preferred_colors" not in self._collected_fields:
            notes     = self._safe_fashion_notes()
            rec_cols  = notes.get("recommended_colors", [])
            skin_tone = self._safe_profile_get("skin_tone", "your skin tone")
            
            if rec_cols:
                color_str = ", ".join(rec_cols[:3])
                return (
                    f"Based on your **{skin_tone}** skin tone, "
                    f"colours like **{color_str}** tend to look stunning on you! 🎨\n\n"
                    f"Any specific colour preferences, or shall I use these suggestions?"
                )
            return "Any colour preferences? (e.g. 'I love red and gold' or 'No preference')"
        
        if "brand_preference" not in self._collected_fields:
            return (
                "Any brand preferences?\n\n"
                "**Zara** | **H&M** | **Myntra labels** | "
                "**Unbranded/Local** | **No preference**"
            )
        
        return self._generate_summary_message()
    
    def _generate_summary_message(self) -> str:
        """
        Generate final confirmation message when all fields collected.
        """
        occ = self._preferences.occasion.title() if self._preferences.occasion else "Casual"
        style = self._preferences.style.title() if self._preferences.style else "Casual"
        budget = self._preferences.budget_range.replace("_", " – ₹").replace("plus", "+") if self._preferences.budget_range else "₹500–2,000"
        colors = ", ".join(self._preferences.preferred_colors[:3]) if self._preferences.preferred_colors else "No preference"
        brand = self._preferences.brand_preference if self._preferences.brand_preference else "No preference"
        
        body_type = self._safe_profile_get("body_type", "your body type")
        
        return (
            f"Perfect! Here is your complete style profile:\n\n"
            f"✅ **Occasion:** {occ}\n"
            f"✅ **Style:** {style}\n"
            f"✅ **Budget:** ₹{budget}\n"
            f"✅ **Colours:** {colors}\n"
            f"✅ **Brand:** {brand}\n\n"
            f"Based on your **{body_type}** body type, "
            f"I'll find outfits that flatter your proportions perfectly. "
            f"Click **'Get My Recommendations'** to see your personalised picks! 🎯"
        )
    
    def _stream_text(self, text: str) -> Generator[str, None, None]:
        """
        Stream text character by character with natural pauses at punctuation.
        Creates a typewriter effect that feels natural.
        """
        for char in text:
            yield char
            # Tiny pause at sentence boundaries for natural feel
            if char in ".!?":
                time.sleep(0.03)
            elif char in ",;:":
                time.sleep(0.01)
    
    # ─────────────────────────────────────────
    # OLLAMA INTEGRATION
    # ─────────────────────────────────────────
    
    def get_system_prompt(self) -> str:
        """
        Build comprehensive system prompt for Llama 3.1.
        Injects physical profile and conversation state.
        """
        notes = self._safe_fashion_notes()
        collected = self._collected_fields
        missing = self.get_missing_fields()
        
        face_shape = self._safe_profile_get("face_shape", "Oval")
        body_type = self._safe_profile_get("body_type", "Rectangle")
        skin_tone = self._safe_profile_get("skin_tone", "Medium")
        undertone = self._safe_profile_get("undertone", "Warm")
        height = self._safe_profile_get("height_estimate", "Average")
        
        rec_necklines = notes.get("recommended_necklines", ["V-neck", "Scoop neck"])
        rec_colors = notes.get("recommended_colors", ["neutral tones"])
        rec_styles = notes.get("clothing_styles", ["A-line", "wrap"])
        avoid = notes.get("avoid", [])
        
        collected_summary = ""
        if self._preferences.occasion:
            collected_summary += f"\n- Occasion: {self._preferences.occasion}"
        if self._preferences.style:
            collected_summary += f"\n- Style: {self._preferences.style}"
        if self._preferences.budget_range:
            collected_summary += f"\n- Budget: {self._preferences.budget_range}"
        if self._preferences.preferred_colors:
            collected_summary += f"\n- Colors: {', '.join(self._preferences.preferred_colors)}"
        if self._preferences.brand_preference:
            collected_summary += f"\n- Brand: {self._preferences.brand_preference}"
        
        missing_str = ", ".join(missing) if missing else "none — ready to recommend!"
        
        return f"""You are FashionBot, a warm, knowledgeable, and witty personal fashion stylist AI. 
You are having a natural conversation with a user to understand their fashion preferences.

USER'S PHYSICAL PROFILE (already analyzed from their photo):
- Face shape: {face_shape}
- Body type: {body_type}  
- Skin tone: {skin_tone}
- Undertone: {undertone}
- Height: {height}

STYLE RECOMMENDATIONS FOR THIS USER:
- Best necklines: {', '.join(rec_necklines[:3])}
- Recommended colors: {', '.join(rec_colors[:3])}
- Flattering styles: {', '.join(rec_styles[:3])}
- Avoid: {', '.join(avoid[:2]) if avoid else 'nothing specific'}

INFORMATION ALREADY COLLECTED IN THIS CONVERSATION:
{collected_summary if collected_summary else "Nothing yet — this is the first message."}

INFORMATION STILL NEEDED:
{missing_str}

CRITICAL CONVERSATION RULES:
1. You are a FRIEND who happens to be a fashion expert — warm, fun, and conversational.
2. NEVER ask for information already collected. If occasion is already known, do NOT ask again.
3. If the user answers multiple questions in one message, acknowledge all of them and only ask about remaining missing fields.
4. Keep responses SHORT — 2-4 sentences maximum. No lists unless asking a question.
5. Ask for only ONE missing piece of information per response.
6. Use the user's physical profile to give personalised suggestions naturally in conversation.
7. When all required fields (occasion, style, budget_range) are collected, give a brief summary and tell the user to click the recommendations button.
8. NEVER output JSON to the user — that is handled internally.
9. Be encouraging and positive — make the user feel confident about their style.
10. If the user seems frustrated or confused, simplify and be extra warm.

CONVERSATION STYLE EXAMPLES:
- Good: "A wedding! How exciting 💍 Since you have a {body_type} figure, an A-line lehenga would look stunning. What style are you leaning towards — ethnic or fusion?"
- Bad: "What style do you prefer? casual/formal/ethnic/western/fusion" (too robotic)
- Good: "Love red and gold together — such a classic combination! 🎨 Just to confirm your budget — are we thinking under ₹2,000 or a bit more?"
- Bad: "What is your budget? under_500/500_2000/2000_5000/5000_plus" (too robotic)

Respond naturally and warmly now."""

    def _ollama_response(self, user_message: str) -> str:
        """Call Ollama and return full response string."""
        try:
            messages = self._build_ollama_messages(user_message)
            response = self._client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": 0.75, "top_p": 0.9, "max_tokens": 300},
            )
            result = response["message"]["content"]
            
            # Record turn
            self.conversation_history.append(ConversationTurn(
                turn_number=self.current_turn,
                user_message=user_message,
                bot_message=result,
            ))
            self.current_turn += 1
            
            # Try to extract any preferences the LLM confirmed
            self._extract_and_update(user_message)
            self._try_extract_final_preferences(result)
            
            return result if result and result.strip() else self._offline_response(user_message)
            
        except Exception as e:
            logger.warning(f"Ollama unavailable: {e}, returning offline message")
            return self._offline_response(user_message)
    
    def _ollama_stream(self, user_message: str) -> Generator[str, None, None]:
        """Stream response from Ollama."""
        try:
            messages = self._build_ollama_messages(user_message)
            stream = self._client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={"temperature": 0.75, "top_p": 0.9, "max_tokens": 300},
            )
            
            full_response = ""
            for chunk in stream:
                content = chunk["message"]["content"]
                if content:
                    full_response += content
                    yield content
            
            # Record turn after streaming
            self.conversation_history.append(ConversationTurn(
                turn_number=self.current_turn,
                user_message=user_message,
                bot_message=full_response,
            ))
            self.current_turn += 1
            
            self._extract_and_update(user_message)
            self._try_extract_final_preferences(full_response)
            
        except Exception as e:
            logger.warning(f"Ollama stream failed: {e}, using offline")
            response = self._offline_response(user_message)
            
            self.conversation_history.append(ConversationTurn(
                turn_number=self.current_turn,
                user_message=user_message,
                bot_message=response,
            ))
            self.current_turn += 1
            
            yield from self._stream_text(response)
    
    def _build_ollama_messages(self, user_message: str) -> List[dict]:
        """Build messages array for Ollama API call."""
        messages = [{"role": "system", "content": self.get_system_prompt()}]
        
        # Add conversation history (last 6 turns max to stay within context)
        for turn in self.conversation_history[-6:]:
            messages.append({"role": "user", "content": turn.user_message})
            messages.append({"role": "assistant", "content": turn.bot_message})
        
        messages.append({"role": "user", "content": user_message})
        return messages
    
    def _try_extract_final_preferences(self, text: str):
        """Try to parse JSON preferences from LLM response."""
        match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if "occasion" in data:
                    for field_name in ["occasion", "style", "budget_range", "brand_preference"]:
                        if field_name in data and data[field_name]:
                            setattr(self._preferences, field_name, data[field_name])
                            self._collected_fields.add(field_name)
                    if "preferred_colors" in data and isinstance(data["preferred_colors"], list):
                        self._preferences.preferred_colors = data["preferred_colors"]
                        self._collected_fields.add("preferred_colors")
            except json.JSONDecodeError:
                pass
    
    # ─────────────────────────────────────────
    # BACKWARD COMPATIBILITY METHODS
    # ─────────────────────────────────────────
    
    def get_opening_message(self) -> str:
        """Get the opening message for the conversation (backward compat)."""
        # Generate personalized opening
        face_shape = self._safe_profile_get("face_shape", "Oval")
        body_type = self._safe_profile_get("body_type", "Rectangle")
        skin_tone = self._safe_profile_get("skin_tone", "Medium")
        
        # Get gender for personalized greeting
        gender = "Not detected"
        try:
            gender = str(getattr(self.profile, "gender", "Not detected") or "Not detected")
        except Exception:
            pass
        
        gender_lower = gender.lower()
        if "female" in gender_lower or "woman" in gender_lower or "girl" in gender_lower:
            greeting_name = "gorgeous"
            style_note    = "Whether it's ethnic elegance or modern western — I've got you covered!"
            occasion_hint = "👗 Wedding | 💼 Office | 🎉 Party | ☕ Casual | 🪔 Festive | 💕 Date | 🏖️ Beach | 🎓 College"
        elif "male" in gender_lower and "fe" not in gender_lower:
            greeting_name = "there"
            style_note    = "Let's find you a sharp, stylish look that fits your vibe perfectly!"
            occasion_hint = "💼 Office | 🎉 Party | ☕ Casual | 🪔 Festive | 💕 Date | 🏖️ Beach | 🎓 College | 🎭 Formal"
        else:
            greeting_name = "there"
            style_note    = "Let's find you the perfect look that expresses your unique style!"
            occasion_hint = "👗 Wedding | 💼 Office | 🎉 Party | ☕ Casual | 🪔 Festive | 💕 Date | 🏖️ Beach | 🎓 College"
        
        notes = self._safe_fashion_notes()
        rec_cols = notes.get("recommended_colors", [])
        col_str = ", ".join(rec_cols[:2]) if rec_cols else "warm tones"
        
        return (
            f"Hello! 👋 I've analyzed your photo.\n\n"
            f"Here is what I found:\n"
            f"- **Body type:** {body_type}\n"
            f"- **Face shape:** {face_shape}\n"
            f"- **Skin tone:** {skin_tone}\n"
            f"- **Recommended colours:** {col_str}\n\n"
            f"Hi {greeting_name}! {style_note}\n\n"
            f"Now let's find your perfect outfit! "
            f"**What occasion are you shopping for?**\n\n"
            f"{occasion_hint}"
        )
    
    def _set_entity(self, key: str, value) -> None:
        """Set an entity value in the conversation state (backward compat)."""
        if not hasattr(self, '_entities') or not isinstance(self._entities, dict):
            self._entities = {}
        self._entities[key] = value
    
    def get_entities(self) -> dict:
        """Get all extracted entities from the conversation (backward compat)."""
        # Convert _preferences to entities dict format
        entities = {}
        if self._preferences.occasion:
            entities["occasion"] = self._preferences.occasion
        if self._preferences.style:
            entities["style"] = self._preferences.style
        if self._preferences.budget_range:
            # Convert budget_range to numeric budget
            budget_map = {
                "under_500": 300,
                "500_2000": 1250,
                "2000_5000": 3500,
                "5000_plus": 7500,
            }
            entities["budget"] = budget_map.get(self._preferences.budget_range, 2000)
            entities["budget_range"] = self._preferences.budget_range
        if self._preferences.preferred_colors:
            entities["preferred_colors"] = self._preferences.preferred_colors
        if self._preferences.brand_preference:
            entities["brand_preference"] = self._preferences.brand_preference
        if self._negative_styles:
            entities["negative_styles"] = self._negative_styles
        if self.is_complete() or self._is_complete:
            entities["ready_to_recommend"] = True
        
        if not hasattr(self, '_entities'):
            self._entities = {}
        self._entities.update(entities)
        
        if not isinstance(self._entities, dict):
            self._entities = {}
        return dict(self._entities)
    
    # ─────────────────────────────────────────
    # MOCK MODE — for testing without Ollama
    # ─────────────────────────────────────────
    
    def _mock_process(self, user_message: str) -> str:
        """Mock responses for MOCK_MODE=1 testing."""
        self._extract_and_update(user_message)
        response = self._offline_response(user_message)
        
        self.conversation_history.append(ConversationTurn(
            turn_number=self.current_turn,
            user_message=user_message,
            bot_message=response,
        ))
        self.current_turn += 1
        return response


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uuid
    from backend.vlm.physical_profile import PhysicalProfile
    
    # Create mock profile
    profile = PhysicalProfile(
        face_shape="oval",
        body_type="hourglass",
        skin_tone="Fitzpatrick III",
        undertone="warm",
        fashion_notes={
            "recommended_colors": ["red", "gold", "coral"],
            "recommended_necklines": ["V-neck", "boat neck"],
            "clothing_styles": ["wrap dresses", "fitted"],
        }
    )
    
    # Create chat engine
    engine = ChatEngine(profile, session_id="test123")
    
    # Simulate conversation
    print("=== Turn 1 ===")
    response = engine.process_message("Hi")
    print(f"Bot: {response}\n")
    
    print("=== Turn 2 ===")
    response = engine.process_message("I'm going to a wedding")
    print(f"Bot: {response}\n")
    
    print("=== Turn 3 ===")
    response = engine.process_message("I prefer formal ethnic wear")
    print(f"Bot: {response}\n")
    
    print("=== Turn 4 ===")
    response = engine.process_message("My budget is around 2000-5000 rupees")
    print(f"Bot: {response}\n")
    
    print("=== Turn 5 ===")
    response = engine.process_message("I like red and gold colors")
    print(f"Bot: {response}\n")
    
    print("=== Turn 6 ===")
    response = engine.process_message("I prefer Myntra brands")
    print(f"Bot: {response}\n")
    
    # Get final preferences
    prefs = engine.get_user_preferences()
    print("\n=== Final Preferences ===")
    print(json.dumps(prefs.to_dict(), indent=2))
