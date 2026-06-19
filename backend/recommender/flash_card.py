"""
flash_card.py
-------------
Stage 6 — Flash Card Recommendation System.

Generates top-N product recommendations with flash card UI for Streamlit.
Each card shows real product images from crawled data, platform badges,
and KG match tags.

Features:
- Real product images from CDN URLs (no placeholders)
- Platform badges (Myntra pink, Flipkart blue, Amazon orange)
- KG match tags (body type, skin tone, occasion)
- Match percentage badge
- Pairs with strip
- Action buttons: Like, Pass, Wishlist, Details
- KG Edge Panel on Details expand
- "Your Wardrobe" expander with Liked/Wishlist tabs

Integration:
- Receives UserState 512D vector from Stage 4
- Receives physical_profile from Stage 2 VLM
- Receives conversation entities from Stage 3
- All three feed into KG scorer → flash cards

Dependencies:
    streamlit, torch, networkx

Usage:
    recommender = FlashCardRecommender(kg, scorer)
    
    cards = recommender.get_recommendations(
        user_state=user_state,
        physical_profile=profile,
        conversation_entities=entities,
        n=3
    )
"""

import logging
from io import BytesIO
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any

import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class FlashCard:
    """Flash card for a product recommendation."""
    product_id: str
    name: str
    brand: str
    price: float
    image_url: str = ""
    product_url: str = ""
    platform: str = ""
    category: str = ""
    rating: float = 0.0
    review_count: int = 0
    original_price: Optional[float] = None
    discount: Optional[float] = None
    
    # KG data
    kg_score: float = 0.0
    match_reasons: List[str] = field(default_factory=list)
    
    # Match tags (only show true matches)
    suits_body_type: bool = False
    suits_skin_tone: bool = False
    suits_occasion: bool = False
    
    # Pairs with
    pairs_with: List[Dict] = field(default_factory=list)
    
    # KG edges (for details panel)
    kg_edges: Dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RecommendationResult:
    """Result of recommendation generation."""
    cards: List[FlashCard]
    total_scored: int
    query_used: Dict = field(default_factory=dict)
    products_crawled: int = 0
    products_shown: int = 0
    session_id: str = ""
    
    def to_dict(self) -> dict:
        return {
            "cards": [c.to_dict() for c in self.cards],
            "total_scored": self.total_scored,
            "query_used": self.query_used,
            "products_crawled": self.products_crawled,
            "products_shown": self.products_shown,
            "session_id": self.session_id,
        }


# ─────────────────────────────────────────────
# Platform Badge Colors
# ─────────────────────────────────────────────

PLATFORM_COLORS = {
    "Myntra": "#FF3F6C",
    "Flipkart": "#2874F0",
    "Amazon": "#FF9900",
}

PLATFORM_BADGES = {
    "Myntra": "🛍️ Myntra",
    "Flipkart": "🛒 Flipkart",
    "Amazon": "📦 Amazon",
}


# ─────────────────────────────────────────────
# Flash Card Recommender
# ─────────────────────────────────────────────

class FlashCardRecommender:
    """
    Generates flash card recommendations with full KG integration.
    
    Usage:
        recommender = FlashCardRecommender(kg, scorer)
        result = recommender.get_recommendations(
            user_state, profile, entities, n=3
        )
    """
    
    DEFAULT_N = 3
    
    def __init__(
        self,
        kg,
        scorer,
    ):
        self.kg = kg
        self.scorer = scorer
        
        # Session state for liked/wishlist
        if 'liked_items' not in st.session_state:
            st.session_state.liked_items = []
        if 'wishlist' not in st.session_state:
            st.session_state.wishlist = []
        if 'recommendation_session' not in st.session_state:
            st.session_state.recommendation_session = {}
        
        logger.info("FlashCardRecommender initialized")
    
    def get_recommendations(
        self,
        user_state: Any,
        physical_profile: Any,
        conversation_entities: Any,
        n: int = DEFAULT_N,
        session_id: str = "",
    ) -> RecommendationResult:
        """
        Get top-N product recommendations as flash cards.
        
        Parameters:
        -----------
        user_state : UserState from Stage 4
        physical_profile : PhysicalProfile from Stage 2
        conversation_entities : Entities from Stage 3
        n : Number of cards
        session_id : Session identifier
        
        Returns:
        --------
        RecommendationResult with flash cards
        """
        
        # Score products using KG scorer (Wang et al. equations)
        scored_products = self.scorer.score_products(
            user_state=user_state,
            physical_profile=physical_profile,
            conversation_entities=conversation_entities,
            limit=n * 3,  # Get more to filter out already liked
        )
        
        total_scored = len(scored_products)
        
        # Filter out already liked/wishlisted
        liked_ids = {item['product_id'] for item in st.session_state.liked_items}
        wishlist_ids = {item['product_id'] for item in st.session_state.wishlist}
        exclude_ids = liked_ids.union(wishlist_ids)
        
        # Convert to FlashCards
        cards = []
        for sp in scored_products:
            if sp.product_id in exclude_ids:
                continue
            
            # Get KG edges for details panel
            kg_edges = self.scorer.get_kg_edges(sp.product_id)
            
            # Determine match tags
            body_type_match = any("body type" in r.lower() for r in sp.match_reasons)
            skin_tone_match = any("skin tone" in r.lower() or "flattering color" in r.lower() for r in sp.match_reasons)
            occasion_match = any("occasion" in r.lower() for r in sp.match_reasons)
            
            card = FlashCard(
                product_id=sp.product_id,
                name=sp.name,
                brand=sp.brand,
                price=sp.price,
                original_price=getattr(sp, 'original_price', None),
                discount=getattr(sp, 'discount', None),
                image_url=sp.image_url,
                product_url=sp.product_url,
                platform=sp.platform,
                category=sp.category,
                rating=sp.rating,
                review_count=sp.review_count,
                kg_score=sp.p_rec,
                match_reasons=sp.match_reasons,
                suits_body_type=body_type_match,
                suits_skin_tone=skin_tone_match,
                suits_occasion=occasion_match,
                pairs_with=sp.pairs_with,
                kg_edges=kg_edges,
            )
            
            cards.append(card)
            
            if len(cards) >= n:
                break
        
        # Build query info
        query_used = {
            "body_type": getattr(physical_profile, 'body_type', ''),
            "skin_tone": getattr(physical_profile, 'skin_tone', ''),
            "occasion": getattr(conversation_entities, 'occasion', ''),
            "budget": getattr(conversation_entities, 'budget', 0),
        }
        
        # Store session info
        session_info = {
            "query_used": query_used,
            "products_crawled": len(self.kg.products) if hasattr(self.kg, 'products') else 0,
            "products_shown": len(cards),
            "actions_taken": [],
        }
        st.session_state.recommendation_session = session_info
        
        result = RecommendationResult(
            cards=cards,
            total_scored=total_scored,
            query_used=query_used,
            products_crawled=session_info["products_crawled"],
            products_shown=len(cards),
            session_id=session_id,
        )
        
        logger.info(f"Generated {len(cards)} flash cards from {total_scored} scored products")
        
        return result
    
    def process_action(
        self,
        card_id: str,
        action: str,
    ) -> Dict[str, Any]:
        """
        Process user action on a flash card.
        
        Parameters:
        -----------
        card_id : str
            Product ID
        action : str
            "like", "pass", "wishlist", "details"
        
        Returns:
        --------
        dict with action result
        """
        
        # Find the card
        card = None
        for c in st.session_state.get('current_cards', []):
            if c.product_id == card_id:
                card = c
                break
        
        if action == "like":
            if card:
                st.session_state.liked_items.append(card.to_dict())
                # Record action
                if 'recommendation_session' in st.session_state:
                    st.session_state.recommendation_session.setdefault('actions_taken', []).append({
                        "product_id": card_id,
                        "action": "like"
                    })
                return {"success": True, "action": "like", "message": "Added to Liked ♥"}
        
        elif action == "pass":
            # Record action
            if 'recommendation_session' in st.session_state:
                st.session_state.recommendation_session.setdefault('actions_taken', []).append({
                    "product_id": card_id,
                    "action": "pass"
                })
            return {"success": True, "action": "pass", "message": "Passed ✕"}
        
        elif action == "wishlist":
            if card:
                # Check if already in wishlist
                existing_ids = {item['product_id'] for item in st.session_state.wishlist}
                if card_id not in existing_ids:
                    st.session_state.wishlist.append(card.to_dict())
                # Record action
                if 'recommendation_session' in st.session_state:
                    st.session_state.recommendation_session.setdefault('actions_taken', []).append({
                        "product_id": card_id,
                        "action": "wishlist"
                    })
                return {"success": True, "action": "wishlist", "message": "Added to Wishlist ⭐"}
        
        elif action == "details":
            # Return details info
            if card:
                return {
                    "success": True,
                    "action": "details",
                    "edges": card.kg_edges,
                    "product": card.to_dict(),
                }
        
        return {"success": False, "action": action, "message": "Unknown action"}
    
    def get_more_recommendations(
        self,
        user_state: Any,
        physical_profile: Any,
        conversation_entities: Any,
        n: int = DEFAULT_N,
    ) -> RecommendationResult:
        """Get next batch of recommendations after actions taken."""
        
        # Get all products excluding liked/wishlisted
        liked_ids = {item['product_id'] for item in st.session_state.liked_items}
        wishlist_ids = {item['product_id'] for item in st.session_state.wishlist}
        
        # Score all products again but skip already shown
        all_scored = self.scorer.score_products(
            user_state=user_state,
            physical_profile=physical_profile,
            conversation_entities=conversation_entities,
            limit=50,
        )
        
        # Filter
        exclude_ids = liked_ids.union(wishlist_ids)
        
        cards = []
        for sp in all_scored:
            if sp.product_id in exclude_ids:
                continue
            
            kg_edges = self.scorer.get_kg_edges(sp.product_id)
            
            body_type_match = any("body type" in r.lower() for r in sp.match_reasons)
            skin_tone_match = any("skin tone" in r.lower() or "flattering color" in r.lower() for r in sp.match_reasons)
            occasion_match = any("occasion" in r.lower() for r in sp.match_reasons)
            
            card = FlashCard(
                product_id=sp.product_id,
                name=sp.name,
                brand=sp.brand,
                price=sp.price,
                image_url=sp.image_url,
                product_url=sp.product_url,
                platform=sp.platform,
                category=sp.category,
                rating=sp.rating,
                review_count=sp.review_count,
                kg_score=sp.p_rec,
                match_reasons=sp.match_reasons,
                suits_body_type=body_type_match,
                suits_skin_tone=skin_tone_match,
                suits_occasion=occasion_match,
                pairs_with=sp.pairs_with,
                kg_edges=kg_edges,
            )
            
            cards.append(card)
            
            if len(cards) >= n:
                break
        
        return RecommendationResult(
            cards=cards,
            total_scored=len(all_scored),
            products_shown=len(cards),
        )


# ─────────────────────────────────────────────
# UI Rendering Functions
# ─────────────────────────────────────────────

def render_flash_card(card: FlashCard, key_prefix: str = "") -> bool:
    """
    Render a single flash card with Streamlit components.
    
    Returns True if card should be removed from view.
    """
    
    remove_card = False
    
    # CSS for card styling
    st.markdown("""
    <style>
    .flash-card-container {
        background-color: #0D0D0D;
        border-radius: 20px;
        border: 1px solid #2a2a2a;
        padding: 0;
        overflow: hidden;
        margin-bottom: 20px;
    }
    .flash-card-image {
        width: 100%;
        height: 280px;
        object-fit: cover;
    }
    .flash-card-content {
        padding: 16px;
    }
    .flash-card-title {
        font-size: 18px;
        font-weight: 600;
        color: #ffffff;
        margin-bottom: 8px;
    }
    .flash-card-brand {
        font-size: 14px;
        color: #a0a0a0;
        margin-bottom: 4px;
    }
    .flash-card-price {
        font-size: 20px;
        font-weight: 700;
        color: #9d4edd;
        margin-bottom: 12px;
    }
    .platform-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        color: white;
        margin-right: 8px;
    }
    .match-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .match-true {
        background-color: rgba(82, 183, 136, 0.2);
        color: #52b788;
        border: 1px solid #52b788;
    }
    .score-badge {
        display: inline-block;
        background: linear-gradient(135deg, #9d4edd, #7b2cbf);
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 16px;
        font-weight: 700;
        color: white;
    }
    .pairs-strip {
        display: flex;
        gap: 8px;
        margin-top: 12px;
        padding-top: 12px;
        border-top: 1px solid #2a2a2a;
    }
    .pair-item {
        width: 50px;
        height: 50px;
        border-radius: 8px;
        overflow: hidden;
    }
    .pair-item img {
        width: 100%;
        height: 100%;
        object-fit: cover;
    }
    .reason-item {
        font-size: 12px;
        color: #52b788;
        margin-bottom: 4px;
    }
    .rating-stars {
        color: #FFD700;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Platform color
    platform_color = PLATFORM_COLORS.get(card.platform, "#666666")
    
    with st.container():
        # Card container
        st.markdown('<div class="flash-card-container">', unsafe_allow_html=True)
        
        # Image
        if card.image_url:
            st.markdown(f'<img class="flash-card-image" src="{card.image_url}" onerror="this.style.display=\'none\'">', 
                       unsafe_allow_html=True)
        else:
            # Fallback
            st.markdown(f"""
            <div class="flash-card-image" style="background: linear-gradient(135deg, #2a2a4e, #1a1a2e); 
                        display: flex; align-items: center; justify-content: center;">
                <span style="font-size: 48px; color: #666;">🛍️</span>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<div class="flash-card-content">', unsafe_allow_html=True)
        
        # Platform badge + Score
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Platform badge
            st.markdown(f"""
            <span class="platform-badge" style="background-color: {platform_color};">
                {PLATFORM_BADGES.get(card.platform, card.platform)}
            </span>
            """, unsafe_allow_html=True)
            
            # Rating
            if card.rating > 0:
                stars = "★" * int(card.rating) + "☆" * (5 - int(card.rating))
                st.markdown(f'<div class="rating-stars">{stars} {card.rating:.1f} ({card.review_count})</div>', 
                           unsafe_allow_html=True)
        
        with col2:
            # Score badge
            score_pct = round(card.kg_score * 100)
            st.markdown(f'<div class="score-badge">{score_pct}%</div>', unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)  # End content div
        
        st.markdown("---")
        
        # Product info
        st.markdown(f"**{card.name}**", unsafe_allow_html=True)
        st.markdown(f"_{card.brand}_", unsafe_allow_html=True)
        
        # Price
        price_str = f"₹{card.price:,.0f}"
        if card.original_price and card.original_price > card.price:
            price_str += f" ~~₹{card.original_price:,.0f}~~"
            if card.discount:
                price_str += f" (-{card.discount:.0f}%)"
        st.markdown(f"**{price_str}**", unsafe_allow_html=True)
        
        # Match tags (only show true ones)
        tags_html = ""
        if card.suits_body_type:
            tags_html += '<span class="match-badge match-true">👤 Body Type</span>'
        if card.suits_skin_tone:
            tags_html += '<span class="match-badge match-true">🎨 Skin Tone</span>'
        if card.suits_occasion:
            tags_html += '<span class="match-badge match-true">📍 Occasion</span>'
        
        if tags_html:
            st.markdown(tags_html, unsafe_allow_html=True)
        
        # Match reasons
        if card.match_reasons:
            st.caption("**Why this matches:**")
            for reason in card.match_reasons[:3]:
                st.markdown(f'<div class="reason-item">✓ {reason}</div>', unsafe_allow_html=True)
        
        # Pairs with strip
        if card.pairs_with:
            st.caption("**Pairs with:**")
            pairs_html = '<div class="pairs-strip">'
            for pair in card.pairs_with[:3]:
                if pair.get('image_url'):
                    pairs_html += f"""
                    <div class="pair-item">
                        <img src="{pair['image_url']}" onerror="this.style.display='none'">
                    </div>
                    """
                else:
                    pairs_html += '<div class="pair-item" style="background:#2a2a4e;display:flex;align-items:center;justify-content:center;">🛍️</div>'
            pairs_html += '</div>'
            st.markdown(pairs_html, unsafe_allow_html=True)
        
        # Action buttons
        st.markdown("---")
        
        btn_col1, btn_col2, btn_col3, btn_col4, btn_col5 = st.columns(5)

        action_result = None

        with btn_col1:
            if st.button("♥ Like", key=f"{key_prefix}_like_{card.product_id}", width="stretch"):
                action_result = "like"

        with btn_col2:
            if st.button("✕ Pass", key=f"{key_prefix}_pass_{card.product_id}", width="stretch"):
                action_result = "pass"

        with btn_col3:
            in_wishlist = any(item['product_id'] == card.product_id for item in st.session_state.wishlist)
            wishlist_label = "⭐ Wishlisted" if in_wishlist else "⭐ Wishlist"
            if st.button(wishlist_label, key=f"{key_prefix}_wish_{card.product_id}", width="stretch"):
                action_result = "wishlist"

        with btn_col4:
            if st.button("🔍 Details", key=f"{key_prefix}_details_{card.product_id}", width="stretch"):
                action_result = "details"

        with btn_col5:
            if st.button("👗 Try On", key=f"{key_prefix}_tryon_{card.product_id}", width="stretch"):
                action_result = "tryon"

        recommender = st.session_state.get('flash_recommender')
        if recommender and action_result:
            result = recommender.process_action(card.product_id, action_result)

            if action_result == "like":
                st.toast(result.get('message', 'Added to Liked ♥'), icon="♥")
                remove_card = True
            elif action_result == "pass":
                st.toast(result.get('message', 'Passed ❌'), icon="❌")
                remove_card = True
            elif action_result == "wishlist":
                st.toast(result.get('message', 'Added to Wishlist ⭐'), icon="⭐")
            elif action_result == "details":
                st.markdown("---")
                _render_kg_edges_panel(card.kg_edges)
            elif action_result == "tryon":
                st.session_state[f"show_tryon_{card.product_id}"] = True

        st.markdown('</div>', unsafe_allow_html=True)  # End container

    # Render tryon OUTSIDE the card container to avoid nesting issues
    if st.session_state.get(f"show_tryon_{card.product_id}"):
        _render_tryon_section(card, key_prefix=key_prefix)

    return remove_card


def _render_tryon_section(card: FlashCard, key_prefix: str = ""):
    from io import BytesIO as _BytesIO
    from PIL import Image as _Image

    result_key = f"tryon_result_{key_prefix}_{card.product_id}"

    st.markdown("---")
    st.markdown(f"### 👗 Virtual Try-On — {card.name}")

    # ── Show existing result if already generated ──────────────
    if result_key in st.session_state:
        prev_bytes, prev_prompt = st.session_state[result_key]
        prev_img = _Image.open(_BytesIO(prev_bytes))

        st.success("✅ Virtual Try-On ready!")

        img_col, info_col = st.columns([2, 1])
        with img_col:
            st.image(prev_img,
                     caption=f"Try-On: {card.name}",
                     use_container_width=True)
        with info_col:
            st.markdown("**Generated using:**")
            if prev_prompt.hairstyle:
                st.caption("💇 Hairstyle")
                st.write(f"• {prev_prompt.hairstyle[:80]}")
            if prev_prompt.stage6_product:
                st.caption("👗 Outfit")
                for v in list(prev_prompt.stage6_product.values())[:3]:
                    st.write(f"• {str(v)[:50]}")
            if prev_prompt.stage3_chat:
                st.caption("🎭 Occasion")
                for v in list(prev_prompt.stage3_chat.values())[:2]:
                    st.write(f"• {str(v)[:50]}")

        buf = _BytesIO()
        prev_img.save(buf, format="PNG")
        st.download_button(
            label     = "⬇️ Download Try-On Image",
            data      = buf.getvalue(),
            file_name = f"tryon_{card.product_id}.png",
            mime      = "image/png",
            key       = f"tryon_dl_{key_prefix}_{card.product_id}",
        )
        if st.button("🔄 Generate New Try-On",
                     key=f"tryon_regen_{key_prefix}_{card.product_id}"):
            del st.session_state[result_key]
            st.rerun()
        return

    # ── Preview panel ───────────────────────────────────────────
    chat_entities    = st.session_state.get("chat_entities", {}) or {}
    physical_profile = st.session_state.get("physical_profile")
    face_analysis    = st.session_state.get("face_analysis")

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.caption("👗 **Outfit**")
        st.write(f"**{card.name}**")
        st.write(f"Brand: {card.brand}")
        st.write(f"Category: {card.category}")
    with col_b:
        st.caption("🎭 **Occasion & Style**")
        st.write(f"Occasion: {chat_entities.get('occasion','—')}")
        st.write(f"Style: {chat_entities.get('style','—')}")
        colors = chat_entities.get('preferred_colors', [])
        st.write(f"Colors: {', '.join(colors) if colors else '—'}")
    with col_c:
        st.caption("💇 **Hairstyle**")
        if face_analysis:
            face_shape = getattr(face_analysis, 'face_shape', '—') or '—'
            gender     = getattr(face_analysis, 'gender', 'female') or 'female'
            skin_tone  = getattr(face_analysis, 'skin_tone', '—') or '—'
            st.write(f"Face: {face_shape}")
            st.write(f"Gender: {gender}")
            st.write(f"Skin: {skin_tone}")
            from backend.sd.tryon import FACE_SHAPE_HAIRSTYLE
            gkey    = "female" if "female" in gender.lower() else "male"
            preview = FACE_SHAPE_HAIRSTYLE.get(
                face_shape.lower(), {}
            ).get(gkey, "Natural style")
            st.caption(f"*{preview[:55]}*")
        else:
            st.write("Upload photo in Stage 1")
    with col_d:
        st.caption("👟 **Footwear & Accessories**")
        from backend.sd.tryon import CATEGORY_FULL_OUTFIT
        outfit = CATEGORY_FULL_OUTFIT.get((card.category or "").lower(), {})
        st.write(f"👟 {outfit.get('footwear','—')[:45]}")
        st.write(f"💍 {outfit.get('accessory','—')[:45]}")

    st.markdown("---")

    # ── Strength slider ─────────────────────────────────────────
    strength = st.slider(
        "Outfit Transformation Intensity",
        min_value = 0.35,
        max_value = 0.70,
        value     = 0.60,
        step      = 0.05,
        key       = f"tryon_strength_{key_prefix}_{card.product_id}",
        help      = "0.35 subtle | 0.55 balanced | 0.70 strong",
    )

    # ── Check photo ─────────────────────────────────────────────
    if not st.session_state.get("uploaded_image"):
        st.warning("⚠️ Upload your photo in Stage 1 first.")
        return

    # ── Use st.form so button does not trigger page rerun ───────
    # st.form keeps the execution context alive for the full
    # duration of the generation without Streamlit interrupting
    with st.form(key=f"tryon_form_{key_prefix}_{card.product_id}"):
        submitted = st.form_submit_button(
            "✨ Generate Virtual Try-On",
            type = "primary",
            use_container_width = True,
        )

    if submitted:
        progress_placeholder = st.empty()
        progress_placeholder.info(
            "🎨 Loading SD model and generating your try-on image... "
            "This takes ~30 seconds on RTX 3050. Please wait."
        )

        try:
            # Cache SDTryOn so model loads only once per session
            if "sd_tryon_instance" not in st.session_state:
                from backend.sd.tryon import SDTryOn
                logger.info("[TryOn] Creating SDTryOn instance")
                progress_placeholder.info("⏳ Loading Stable Diffusion model (8 sec)...")
                st.session_state.sd_tryon_instance = SDTryOn()

            tryon = st.session_state.sd_tryon_instance
            logger.info(f"[TryOn] Generating for: {card.name}")
            progress_placeholder.info(
                f"🎨 Generating virtual try-on for {card.name}... (~20 sec)"
            )

            result_img, prompt = tryon.generate_from_session(
                session_state = st.session_state,
                flash_card    = card,
                strength      = strength,
            )

            logger.info("[TryOn] ✅ Generation complete")
            progress_placeholder.empty()

            # Save as bytes — survives Streamlit reruns
            buf = _BytesIO()
            result_img.save(buf, format="PNG")
            st.session_state[result_key] = (buf.getvalue(), prompt)

            st.rerun()

        except Exception as e:
            progress_placeholder.empty()
            st.error(f"❌ Try-On failed: {str(e)}")
            st.exception(e)
            logger.exception(f"[TryOn] Generation error: {e}")


def _render_kg_edges_panel(edges: Dict):
    """Render the KG Edge Panel for product details."""
    
    with st.expander("🔗 Knowledge Graph Edges", expanded=True):
        st.subheader("Product Relations")
        
        # suits_body_type
        if edges.get("suits_body_type"):
            st.write("**👤 Suits Body Type:**")
            for item in edges["suits_body_type"]:
                st.write(f"  • {item.get('name', '')}")
        
        # suits_skin_tone
        if edges.get("suits_skin_tone"):
            st.write("**🎨 Suits Skin Tone:**")
            for item in edges["suits_skin_tone"]:
                st.write(f"  • {item.get('name', '')}")
        
        # suits_occasion
        if edges.get("suits_occasion"):
            st.write("**📍 Suits Occasion:**")
            for item in edges["suits_occasion"]:
                st.write(f"  • {item.get('name', '')}")
        
        # pairs_with
        if edges.get("pairs_with"):
            st.write("**🔗 Pairs With:**")
            for item in edges["pairs_with"]:
                st.write(f"  • {item.get('name', '')} - ₹{item.get('price', 0):,.0f}")
        
        # has_color
        if edges.get("has_color"):
            st.write("**🎨 Available Colors:**")
            for item in edges["has_color"]:
                hex_code = item.get('hex', '')
                if hex_code:
                    st.write(f"  • {item.get('name', '')} <span style='display:inline-block;width:16px;height:16px;background:{hex_code};border-radius:50%;vertical-align:middle;margin-left:4px;'></span>", 
                            unsafe_allow_html=True)
                else:
                    st.write(f"  • {item.get('name', '')}")
        
        # inspired_by
        if edges.get("inspired_by"):
            st.write("**✨ Inspired By:**")
            for item in edges["inspired_by"]:
                st.write(f"  • {item.get('name', '')}")
        
        # available_on
        if edges.get("available_on"):
            st.write("**🛒 Available On:**")
            for item in edges["available_on"]:
                display = item.get('display_name', item.get('name', ''))
                color = PLATFORM_COLORS.get(display, "#666")
                st.write(f"  • <span style='color:{color};font-weight:bold;'>{display}</span>", 
                        unsafe_allow_html=True)


def render_wardrobe():
    """Render the 'Your Wardrobe' expander with Liked and Wishlist tabs."""
    
    with st.expander("👗 Your Wardrobe", expanded=False):
        tab1, tab2 = st.tabs(["♥ Liked Items", "⭐ Wishlist"])
        
        with tab1:
            liked = st.session_state.get('liked_items', [])
            if liked:
                for item in liked:
                    col1, col2, col3 = st.columns([1, 2, 1])
                    
                    with col1:
                        if item.get('image_url'):
                            st.image(item['image_url'], width=60)
                        else:
                            st.write("🛍️")
                    
                    with col2:
                        st.write(f"**{item['name']}**")
                        st.caption(f"{item['brand']} • ₹{item['price']:,.0f}")
                    
                    with col3:
                        platform = item.get('platform', '')
                        if platform:
                            color = PLATFORM_COLORS.get(platform, '#666')
                            st.markdown(f'<span style="color:{color};font-weight:bold;">{platform}</span>', 
                                       unsafe_allow_html=True)
                    
                    st.divider()
            else:
                st.info("No liked items yet. Browse recommendations and tap ♥ to save!")
        
        with tab2:
            wishlist = st.session_state.get('wishlist', [])
            if wishlist:
                for item in wishlist:
                    col1, col2, col3 = st.columns([1, 2, 1])
                    
                    with col1:
                        if item.get('image_url'):
                            st.image(item['image_url'], width=60)
                        else:
                            st.write("🛍️")
                    
                    with col2:
                        st.write(f"**{item['name']}**")
                        st.caption(f"{item['brand']} • ₹{item['price']:,.0f}")
                    
                    with col3:
                        platform = item.get('platform', '')
                        if platform:
                            color = PLATFORM_COLORS.get(platform, '#666')
                            st.markdown(f'<span style="color:{color};font-weight:bold;">{platform}</span>', 
                                       unsafe_allow_html=True)
                    
                    st.divider()
            else:
                st.info("Your wishlist is empty. Tap ⭐ on items you love!")


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    from backend.kg.fashion_kg import FashionKG
    from backend.kg.rgcn import KGScorer, PhysicalProfile, ConversationEntities
    
    # Initialize KG and scorer
    kg = FashionKG()
    kg.load_crawled_data()
    kg.build_edges()
    
    scorer = KGScorer(kg)
    
    # Create recommender
    recommender = FlashCardRecommender(kg, scorer)
    
    # Test input
    profile = PhysicalProfile(
        body_type="hourglass",
        skin_tone="fair_porcelain",
        face_shape="oval"
    )
    
    entities = ConversationEntities(
        occasion="wedding_guest",
        budget=50000,
        style_preferences=["ethnic"],
        negative_styles=["casual"],
    )
    
    # Get recommendations
    result = recommender.get_recommendations(
        user_state=[0.5] * 512,
        physical_profile=profile,
        conversation_entities=entities,
        n=3,
    )
    
    print(f"\n=== Got {len(result.cards)} flash cards ===")
    for card in result.cards:
        print(f"\n{card.name}")
        print(f"  Platform: {card.platform}")
        print(f"  Score: {card.kg_score:.2%}")
        print(f"  Match reasons: {card.match_reasons[:2]}")
