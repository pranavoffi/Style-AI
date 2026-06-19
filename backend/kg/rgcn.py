"""
rgcn.py
-------
Stage 5b — Relational Graph Convolutional Network with Wang et al. scoring.

Implements the scoring formula from Wang et al. IEEE TKDE 2024:
- p_entity: Time-Aware Attention score (Equation 7)
- p_context: Contextual score (color harmony + occasion match + style penalty)
- p_rec = μ * p_entity + (1-μ) * p_context (Equation 10)

With hard filters for:
- Body type incompatibility → score −0.8
- Budget exceeded → score −0.4  
- Negative style match → score −0.6 per hit

Dependencies:
    pip install torch torch-geometric

Usage:
    scorer = KGScorer(kg)
    results = scorer.score_products(
        user_state=512D_vector,
        physical_profile={body_type, skin_tone, face_shape},
        conversation_entities={occasion, budget, style_preferences, negative_styles},
        products=product_list
    )
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

# Wang et al. scoring parameters
LAMBDA = 1.5  # Time-aware attention decay
MU = 0.5  # Weight for entity vs context

# Hard filter penalties
PENALTY_BODY_TYPE_INCOMPATIBLE = -0.8
PENALTY_BUDGET_EXCEEDED = -0.4
PENALTY_NEGATIVE_STYLE = -0.6

# Score bounds
MIN_SCORE = 0.0
MAX_SCORE = 1.0


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class ScoredProduct:
    """Product with scoring information."""
    product_id: str
    name: str
    brand: str
    price: float
    image_url: str
    product_url: str
    platform: str
    category: str
    rating: float
    review_count: int
    kg_score: float = 0.0
    p_entity: float = 0.0
    p_context: float = 0.0
    p_rec: float = 0.0
    match_reasons: List[str] = field(default_factory=list)
    pairs_with: List[Dict] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "product_id": self.product_id,
            "name": self.name,
            "brand": self.brand,
            "price": self.price,
            "image_url": self.image_url,
            "product_url": self.product_url,
            "platform": self.platform,
            "category": self.category,
            "rating": self.rating,
            "review_count": self.review_count,
            "kg_score": self.kg_score,
            "p_entity": self.p_entity,
            "p_context": self.p_context,
            "p_rec": self.p_rec,
            "match_reasons": self.match_reasons,
            "pairs_with": self.pairs_with,
        }


@dataclass
class PhysicalProfile:
    """User's physical profile from VLM."""
    body_type: str = ""
    skin_tone: str = ""
    face_shape: str = ""


@dataclass
class ConversationEntities:
    """Entities extracted from chat conversation."""
    occasion: str = ""
    budget: float = 0.0
    budget_range: str = ""
    style_preferences: List[str] = field(default_factory=list)
    negative_styles: List[str] = field(default_factory=list)
    mentioned_items: List[str] = field(default_factory=list)
    preferred_colors: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────
# Color Harmony Mappings
# ─────────────────────────────────────────────

# Skin tone to flattering colors mapping
SKIN_TONE_COLORS = {
    "fair_porcelain": ["pastels", "soft-pinks", "blues", "emerald", "burgundy", "cream",
                       "red", "pink", "navy", "emerald"],
    "light_beige": ["warm-browns", "terracotta", "coral", "peach", "olive", "navy",
                   "brown", "beige", "cream", "coral"],
    "wheatish_medium": ["earth-tones", "rust", "gold", "jewel-tones", "maroon", "mustard",
                       "orange", "brown", "gold", "green"],
    "olive_tan": ["terracotta", "burnt-orange", "gold", "cream", "brown", "olive",
                 "mustard", "rust", "burgundy"],
    "brown_deep": ["bright-colors", "white", "black", "jewel-tones", "purple", "red",
                  "emerald", "royal-blue", "gold"],
    "deep_ebony": ["bright-white", "neon", "metallic", "royal-blue", "emerald", "rich-red",
                  "gold", "silver", "coral"],
}

# Undertone to color harmony
UNDERONE_HARMONY = {
    "warm": ["red", "orange", "yellow", "pink", "coral", "gold", "mustard", "brown",
            "burgundy", "terracotta", "peach", "cream"],
    "cool": ["blue", "green", "purple", "pink", "silver", "navy", "teal", "lavender",
            "mint", "emerald", "burgundy"],
    "neutral": ["black", "white", "grey", "beige", "brown", "navy", "cream", "olive"],
}

# Body type to flattering colors
BODY_TYPE_COLORS = {
    "hourglass": ["wrap-dresses", "fit-and-flare", "bodycon"],
    "pear": ["a-line", "empire-waist", "dark-colors-bottom"],
    "apple": ["empire-waist", "vertical-lines", "dark-colors"],
    "rectangle": ["belted", "peplum", "add-curves"],
    "inverted_triangle": ["a-line", "wide-leg", "balance-top"],
    "petite": ["mini", "high-waist", "vertical-lines"],
}


# ─────────────────────────────────────────────
# RGCN Encoder (for link prediction)
# ─────────────────────────────────────────────

class RGCNEncoder(nn.Module):
    """
    Relational Graph Convolutional Network encoder.
    
    Takes entity embeddings, passes through RGCN layers,
    outputs updated embeddings.
    """
    
    def __init__(
        self, 
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Entity embeddings
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        
        # RGCN layers
        self.conv1 = RGCNConv(
            embedding_dim, 
            hidden_dim, 
            num_relations,
            aggr="mean"
        )
        self.conv2 = RGCNConv(
            hidden_dim, 
            embedding_dim, 
            num_relations,
            aggr="mean"
        )
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(embedding_dim)
        
        logger.info(f"RGCNEncoder: {num_entities} entities, {num_relations} relations")
    
    def forward(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        """Forward pass through RGCN layers."""
        
        x = self.entity_embedding.weight
        
        x = self.conv1(x, edge_index, edge_type)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        
        x = self.conv2(x, edge_index, edge_type)
        x = self.layer_norm(x)
        
        return x
    
    def get_embeddings(self) -> torch.Tensor:
        return self.entity_embedding.weight
    
    def set_embeddings(self, embeddings: torch.Tensor):
        assert embeddings.shape == (self.num_entities, self.embedding_dim)
        self.entity_embedding.weight.data = embeddings


# ─────────────────────────────────────────────
# KG Scorer with Wang et al. Equations
# ─────────────────────────────────────────────

class KGScorer:
    """
    Knowledge Graph scorer implementing Wang et al. IEEE TKDE 2024 equations.
    
    Scoring formula:
    - p_entity: Time-Aware Attention (Equation 7)
    - p_context: Contextual score (color harmony + occasion + style)
    - p_rec = μ * p_entity + (1-μ) * p_context (Equation 10)
    
    With hard filters for incompatibilities.
    """
    
    def __init__(
        self,
        kg,
        lambda_param: float = LAMBDA,
        mu_param: float = MU,
    ):
        self.kg = kg
        self.lambda_param = lambda_param
        self.mu_param = mu_param
        self._rgcn_cache = None  # Cache for RGCN scores {entity_id: score}
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load friend's pre-trained RGCN embeddings
        try:
            from backend.kg.rgcn_loader import FriendRGCNLoader
            self.friend_rgcn = FriendRGCNLoader()
            loaded = self.friend_rgcn.load()
            if loaded:
                logger.info("[KGScorer] Friend RGCN embeddings loaded ✅")
            else:
                self.friend_rgcn = None
                logger.warning("[KGScorer] Friend RGCN not available — using rule-based p_entity")
        except Exception as e:
            self.friend_rgcn = None
            logger.warning(f"[KGScorer] Friend RGCN load error: {e}")
        
        logger.info(f"KGScorer initialized with λ={lambda_param}, μ={mu_param}")
    
    def _compute_p_entity(
        self,
        user_state: torch.Tensor,
        product_embeddings: Dict[str, torch.Tensor],
        mentioned_items: List[str],
    ) -> Dict[str, float]:
        """
        Compute Time-Aware Attention score (Equation 7).
        
        p_entity = λ^(i) / Σλ^(j) where i is recency rank
        
        Weights recently mentioned items higher.
        """
        
        p_entity_scores = {}
        
        if not mentioned_items:
            # No recency info, use uniform
            for pid in product_embeddings.keys():
                p_entity_scores[pid] = 0.5
            return p_entity_scores
        
        n = len(mentioned_items)
        
        # Compute weights for each position
        weights = []
        for i in range(n):
            # More recent = higher weight
            weight = (self.lambda_param ** (n - i - 1))
            weights.append(weight)
        
        # Normalize
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        
        # Assign scores based on mention
        for pid in product_embeddings.keys():
            # Check if product is mentioned
            score = 0.0
            for i, item in enumerate(mentioned_items):
                # Simple substring match
                if item.lower() in pid.lower():
                    score = normalized_weights[i]
                    break
            
            # Default: use average of weights for unmentioned
            if score == 0.0:
                score = 1.0 / n if n > 0 else 0.5
            
            p_entity_scores[pid] = score
        
        return p_entity_scores
    
    def _compute_p_context(
        self,
        product,
        physical_profile: PhysicalProfile,
        conversation_entities: ConversationEntities,
    ) -> Tuple[float, List[str]]:
        """
        Compute contextual score from:
        - Color harmony (skin tone → flattering colors)
        - Occasion category match
        - Negative style penalty
        """
        
        score = 0.0
        match_reasons = []
        
        # 1. Color harmony for skin tone
        if physical_profile.skin_tone:
            # Get flattering colors for skin tone
            flattering = SKIN_TONE_COLORS.get(physical_profile.skin_tone, [])
            
            # Check product colors
            product_colors = getattr(product, 'extracted_colors', [])
            
            color_match = False
            for pc in product_colors:
                # Check exact match or category
                for fc in flattering:
                    if fc.replace("-", " ") in pc or pc in fc.replace("-", " "):
                        color_match = True
                        match_reasons.append("✓ Flattering color for skin tone")
                        break
                if color_match:
                    break
            
            if color_match:
                score += 0.3
        
        # 2. Body type compatibility
        if physical_profile.body_type:
            if physical_profile.body_type in getattr(product, 'suits_body_types', []):
                score += 0.3
                match_reasons.append("✓ Suits your body type")
            else:
                # Check for incompatible
                if hasattr(product, 'avoid_body_types'):
                    if physical_profile.body_type in product.avoid_body_types:
                        score += PENALTY_BODY_TYPE_INCOMPATIBLE
                        match_reasons.append("✗ May not suit your body type")
        
        # 3. Occasion match
        if conversation_entities.occasion:
            product_occasions = getattr(product, 'extracted_occasions', [])
            user_occasion = conversation_entities.occasion.lower()
            
            occasion_match = False
            for po in product_occasions:
                if user_occasion in po or po in user_occasion:
                    occasion_match = True
                    match_reasons.append("✓ Right category for occasion")
                    break
            
            if occasion_match:
                score += 0.3
        
        # 4. Style preferences
        if conversation_entities.style_preferences:
            product_style = getattr(product, 'style', '')
            
            for pref in conversation_entities.style_preferences:
                if pref.lower() in product_style.lower():
                    score += 0.2
                    match_reasons.append(f"✓ Matches your {pref} style preference")
        
        # 5. Negative styles (penalty)
        if conversation_entities.negative_styles:
            product_style = getattr(product, 'style', '')
            
            for neg in conversation_entities.negative_styles:
                if neg.lower() in product_style.lower():
                    score += PENALTY_NEGATIVE_STYLE
                    match_reasons.append(f"✗ Contains {neg} style you want to avoid")
        
        # 6. Color preferences
        if conversation_entities.preferred_colors:
            product_colors = getattr(product, 'extracted_colors', [])
            
            for pref_color in conversation_entities.preferred_colors:
                if pref_color.lower() in [c.lower() for c in product_colors]:
                    score += 0.15
                    match_reasons.append(f"✓ Has {pref_color} color you like")
        
        # 7. Budget check
        if conversation_entities.budget > 0:
            if product.price > conversation_entities.budget:
                score += PENALTY_BUDGET_EXCEEDED
                match_reasons.append("✗ Over budget")
        
        # 8. Rating bonus
        if hasattr(product, 'rating') and product.rating >= 4.0:
            score += 0.1
            match_reasons.append("✓ Highly rated")
        
        # 9. Pairs with mentioned items
        if hasattr(product, 'pairs_with') and product.pairs_with:
            if conversation_entities.mentioned_items:
                match_reasons.append("✓ Pairs with your picks")
        
        # Normalize score to [0, 1]
        score = max(MIN_SCORE, min(MAX_SCORE, score))
        
        return score, match_reasons
    
    def _compute_p_rec(
        self,
        p_entity: float,
        p_context: float,
    ) -> float:
        """
        Compute final recommendation score (Equation 10).
        
        p_rec = μ * p_entity + (1-μ) * p_context
        """
        
        return self.mu_param * p_entity + (1 - self.mu_param) * p_context
    
    def score_products(
        self,
        user_state: Any,  # Can be 512D tensor or UserState object
        physical_profile: PhysicalProfile,
        conversation_entities: ConversationEntities,
        products: List = None,
        limit: int = 10,
    ) -> List[ScoredProduct]:
        """
        Score products using Wang et al. equations.
        
        Parameters:
        -----------
        user_state : User state vector (512D)
        physical_profile : Physical profile from VLM
        conversation_entities : Entities from chat
        products : Optional list of products to score (default: all from KG)
        limit : Maximum number of results
        
        Returns:
        --------
        List of ScoredProduct sorted by p_rec score
        """
        
        # Get products to score
        if products is None:
            products = list(self.kg.products.values())
        
        if not products:
            logger.warning("No products to score")
            return []
        
        # Get product embeddings
        product_embeddings = self.kg.get_all_product_embeddings()
        
        # ── Use friend's RGCN embeddings if available ──────────────
        friend_scores = {}
        if hasattr(self, 'friend_rgcn') and self.friend_rgcn is not None:
            try:
                # Get 512D user state vector
                user_vec = None
                if user_state is not None:
                    if hasattr(user_state, 'user_vector'):
                        user_vec = user_state.user_vector
                    elif hasattr(user_state, 'detach'):
                        user_vec = user_state
                    elif isinstance(user_state, (list, tuple)):
                        user_vec = user_state
                
                if user_vec is not None:
                    # Use score_items which returns {entity_id: score} dict
                    self._rgcn_cache = self.friend_rgcn.score_items(user_vec)
                    friend_scores = self._rgcn_cache
            except Exception as e:
                logger.warning(f"[KGScorer] Friend RGCN scoring failed: {e}")
        
        # Get p_entity scores (Time-Aware Attention)
        p_entity_scores = self._compute_p_entity(
            user_state if hasattr(user_state, '__iter__') else None,
            product_embeddings,
            conversation_entities.mentioned_items,
        )
        
        # Score each product
        scored_products = []
        
        for product in products:
            # Get p_entity
            product_id = product.id if hasattr(product, 'id') else str(product)
            p_entity = p_entity_scores.get(product_id, 0.5)
            
            # Blend friend RGCN score into p_entity if available
            # entity_id is product's KG entity_id (101-140)
            product_entity_id = getattr(product, 'entity_id', None)
            if product_entity_id is not None and hasattr(self, '_rgcn_cache') and self._rgcn_cache is not None:
                if product_entity_id in self._rgcn_cache:
                    friend_p = self._rgcn_cache[product_entity_id]
                    # Weighted blend: 60% friend RGCN + 40% existing p_entity
                    p_entity = 0.6 * friend_p + 0.4 * p_entity
                    logger.debug(
                        f"[KGScorer] {product.name}: "
                        f"friend={friend_p:.3f} blended_p_entity={p_entity:.3f}"
                )
            
            # Get p_context and match reasons
            p_context, match_reasons = self._compute_p_context(
                product,
                physical_profile,
                conversation_entities,
            )
            
            # Compute p_rec (final score)
            p_rec = self._compute_p_rec(p_entity, p_context)
            
            # Apply hard filters (already done in p_context)
            # But ensure minimum score
            p_rec = max(MIN_SCORE, p_rec)
            
            # Get pairs_with info
            pairs_with = []
            if hasattr(product, 'pairs_with') and product.pairs_with:
                for pair_id in product.pairs_with[:3]:
                    if pair_id in self.kg.products:
                        pair_prod = self.kg.products[pair_id]
                        pairs_with.append({
                            "product_id": pair_prod.id,
                            "name": pair_prod.name,
                            "image_url": pair_prod.image_url,
                            "price": pair_prod.price,
                        })
            
            # Create scored product
            scored = ScoredProduct(
                product_id=product.id if hasattr(product, 'id') else str(product),
                name=product.name if hasattr(product, 'name') else "Unknown",
                brand=product.brand if hasattr(product, 'brand') else "",
                price=product.price if hasattr(product, 'price') else 0,
                image_url=product.image_url if hasattr(product, 'image_url') else "",
                product_url=product.product_url if hasattr(product, 'product_url') else "",
                platform=product.platform if hasattr(product, 'platform') else "",
                category=product.category if hasattr(product, 'category') else "",
                rating=product.rating if hasattr(product, 'rating') else 0.0,
                review_count=product.review_count if hasattr(product, 'review_count') else 0,
                kg_score=p_rec,
                p_entity=p_entity,
                p_context=p_context,
                p_rec=p_rec,
                match_reasons=match_reasons[:5],  # Max 5 reasons
                pairs_with=pairs_with,
            )
            
            scored_products.append(scored)
        
        # Sort by p_rec score
        scored_products.sort(key=lambda x: x.p_rec, reverse=True)
        
        logger.info(f"Scored {len(scored_products)} products")
        
        return scored_products[:limit]
    
    def get_kg_edges(self, product_id: str) -> Dict[str, List]:
        """Get all KG edges for a product."""
        return self.kg.get_product_edges(product_id)


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from backend.kg.fashion_kg import FashionKG
    
    # Load KG
    kg = FashionKG()
    kg.load_crawled_data()
    kg.build_edges()
    
    # Create scorer
    scorer = KGScorer(kg)
    
    # Test scoring
    profile = PhysicalProfile(
        body_type="hourglass",
        skin_tone="fair_porcelain",
        face_shape="oval"
    )
    
    entities = ConversationEntities(
        occasion="wedding_guest",
        budget=50000,
        style_preferences=["ethnic", "elegant"],
        negative_styles=["casual"],
        preferred_colors=["red", "pink"],
        mentioned_items=["saree", "lehenga"]
    )
    
    # Score products
    results = scorer.score_products(
        user_state=[0.5] * 512,
        physical_profile=profile,
        conversation_entities=entities,
        limit=5
    )
    
    print("\n=== Scored Products ===")
    for i, sp in enumerate(results, 1):
        print(f"\n{i}. {sp.name}")
        print(f"   Brand: {sp.brand}, Price: ₹{sp.price}")
        print(f"   p_entity: {sp.p_entity:.3f}, p_context: {sp.p_context:.3f}, p_rec: {sp.p_rec:.3f}")
        print(f"   Reasons: {sp.match_reasons}")
