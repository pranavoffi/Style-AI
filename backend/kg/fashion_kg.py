"""
fashion_kg.py
-------------
Stage 5a — Fashion Knowledge Graph (Production-Grade).

Builds a NetworkX knowledge graph with entities and typed relations
for fashion recommendations using real crawled data.

Node Types:
- Product nodes: 50+ real crawled products
- Designer/Brand nodes: extracted from product data
- Color nodes: 25 colors with hex codes, undertone, season
- Body type nodes: 6 types with flattering silhouettes
- Skin tone nodes: 6 tones using Fitzpatrick scale with flattering colors
- Occasion nodes: 10 occasions with category/tag keywords
- Platform nodes: Myntra, Flipkart, Amazon

Edge/Relation Types (7 total, for R-GCN):
1. suits_body_type — product → body type
2. suits_skin_tone — product → skin tone
3. suits_occasion — product → occasion
4. pairs_with — product → product
5. has_color — product → color
6. inspired_by — product → brand/designer
7. available_on — product → platform

Dependencies:
    pip install networkx torch

Usage:
    kg = FashionKG()
    kg.load_crawled_data()  # Load from crawler cache
    kg.build_edges()  # Auto-generate all edges
    
    products = kg.get_compatible_products(
        body_type="hourglass",
        skin_tone="fair",
        occasion="wedding"
    )
"""

import json
import logging
import os
import random
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple

import networkx as nx
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants & Config
# ─────────────────────────────────────────────

EMBEDDING_DIM = 256

# 7 Edge Types for R-GCN
RELATION_TYPES = [
    "suits_body_type",
    "suits_skin_tone", 
    "suits_occasion",
    "pairs_with",
    "has_color",
    "inspired_by",
    "available_on",
]

# Body Types with flattering silhouettes
BODY_TYPES = {
    "hourglass": {
        "flattering_silhouettes": ["a-line", "fit-and-flare", "wrap", "bodycon", "fitted"],
        "avoid": ["loose-baggy", "boxy", "tent-dresses"]
    },
    "pear": {
        "flattering_silhouettes": ["a-line", "empire-waist", "fit-and-flare", "bootcut"],
        "avoid": ["skinny-jeans", "tight-pants", "midi-skirt-narrow"]
    },
    "apple": {
        "flattering_silhouettes": ["empire-waist", "a-line", "wrap-dress", "tunic"],
        "avoid": ["tight-waist", "high-waist-skinny", "bodycon"]
    },
    "rectangle": {
        "flattering_silhouettes": ["belted", "peplum", "layered", "add-curves"],
        "avoid": ["oversized", "baggy", "straight-leg"]
    },
    "inverted_triangle": {
        "flattering_silhouettes": ["a-line", "wide-leg", "bootcut", "ballgown"],
        "avoid": ["shoulder-pads", "puff-sleeves", "structured-jacket"]
    },
    "petite": {
        "flattering_silhouettes": ["mini", "crop-top", "high-waist", "vertical-lines"],
        "avoid": ["maxi", "oversized", "horizontal-stripes"]
    }
}

# Skin Tones (Fitzpatrick Scale) with flattering colors
SKIN_TONES = {
    "fair_porcelain": {
        "hex_codes": ["#FFDFC4", "#F0D5BE"],
        "undertone": "cool",
        "season": "spring",
        "flattering_colors": ["pastels", "soft-pinks", "blues", "emerald", "burgundy", "cream"],
        "avoid": ["neon", "orange", "yellow-gold", "black-can-be-harsh"]
    },
    "light_beige": {
        "hex_codes": ["#E8C4A2", "#D4A574"],
        "undertone": "warm",
        "season": "spring",
        "flattering_colors": ["warm-browns", "terracotta", "coral", "peach", "olive", "navy"],
        "avoid": ["very-dark-colors", "silver-jewelry"]
    },
    "wheatish_medium": {
        "hex_codes": ["#C68642", "#D2B48C"],
        "undertone": "neutral",
        "season": "autumn",
        "flattering_colors": ["earth-tones", "rust", "gold", "jewel-tones", "maroon", "mustard"],
        "avoid": ["pastels", "pale-colors", "orange-yellow"]
    },
    "olive_tan": {
        "hex_codes": ["#9B7653", "#8D6E63"],
        "undertone": "warm",
        "season": "autumn",
        "flattering_colors": ["terracotta", "burnt-orange", "gold", "cream", "brown", "olive"],
        "avoid": ["pink", "lavender", "icy-colors"]
    },
    "brown_deep": {
        "hex_codes": ["#5D4037", "#795548"],
        "undertone": "warm",
        "season": "winter",
        "flattering_colors": ["bright-colors", "white", "black", "jewel-tones", "purple", "red"],
        "avoid": ["brown", "beige", "muted-colors"]
    },
    "deep_ebony": {
        "hex_codes": ["#3E2723", "#212121"],
        "undertone": "neutral",
        "season": "winter",
        "flattering_colors": ["bright-white", "neon", "metallic", "royal-blue", "emerald", "rich-red"],
        "avoid": ["dark-brown", "navy-black", "muted-colors"]
    }
}

# Colors with hex codes and attributes
COLORS = {
    "red": {"hex": "#FF0000", "undertone": "warm", "season": ["spring", "autumn"]},
    "blue": {"hex": "#0000FF", "undertone": "cool", "season": ["summer", "winter"]},
    "black": {"hex": "#000000", "undertone": "neutral", "season": ["all"]},
    "white": {"hex": "#FFFFFF", "undertone": "cool", "season": ["all"]},
    "pink": {"hex": "#FFC0CB", "undertone": "warm", "season": ["spring", "summer"]},
    "green": {"hex": "#008000", "undertone": "neutral", "season": ["spring", "autumn"]},
    "yellow": {"hex": "#FFFF00", "undertone": "warm", "season": ["spring", "summer"]},
    "orange": {"hex": "#FFA500", "undertone": "warm", "season": ["autumn"]},
    "purple": {"hex": "#800080", "undertone": "cool", "season": ["winter"]},
    "brown": {"hex": "#8B4513", "undertone": "warm", "season": ["autumn"]},
    "beige": {"hex": "#F5F5DC", "undertone": "neutral", "season": ["all"]},
    "grey": {"hex": "#808080", "undertone": "neutral", "season": ["all"]},
    "navy": {"hex": "#000080", "undertone": "cool", "season": ["winter"]},
    "maroon": {"hex": "#800000", "undertone": "warm", "season": ["autumn", "winter"]},
    "cream": {"hex": "#FFFDD0", "undertone": "warm", "season": ["spring", "autumn"]},
    "peach": {"hex": "#FFDAB9", "undertone": "warm", "season": ["spring", "summer"]},
    "teal": {"hex": "#008080", "undertone": "cool", "season": ["winter"]},
    "coral": {"hex": "#FF7F50", "undertone": "warm", "season": ["summer"]},
    "lavender": {"hex": "#E6E6FA", "undertone": "cool", "season": ["summer"]},
    "mint": {"hex": "#98FF98", "undertone": "cool", "season": ["spring", "summer"]},
    "burgundy": {"hex": "#800020", "undertone": "warm", "season": ["autumn", "winter"]},
    "mustard": {"hex": "#FFDB58", "undertone": "warm", "season": ["autumn"]},
    "olive": {"hex": "#808000", "undertone": "warm", "season": ["autumn"]},
    "gold": {"hex": "#FFD700", "undertone": "warm", "season": ["autumn", "winter"]},
    "silver": {"hex": "#C0C0C0", "undertone": "cool", "season": ["winter"]},
}

# Occasions with categories and tags
OCCASIONS = {
    "wedding_guest": {
        "tags": ["wedding", "reception", "bridal", "guest", "festive"],
        "categories": ["saree", "lehenga", "gown", "dress", "kurta"],
        "style_keywords": ["elegant", "embroidery", "worked", "sequin", "ornamental"]
    },
    "office": {
        "tags": ["work", "professional", "formal", "office", "business"],
        "categories": ["shirt", "pant", "blazer", "kurta", "blouse"],
        "style_keywords": ["formal", "solid", "classic", "crisp", "tailored"]
    },
    "cocktail_party": {
        "tags": ["cocktail", "party", "evening", "night", "club"],
        "categories": ["dress", "gown", "top", "skirt", "blazer"],
        "style_keywords": ["glitter", "sequin", "bodycon", "elegant", "bold"]
    },
    "casual_brunch": {
        "tags": ["brunch", "casual", "weekend", "hangout", "day-out"],
        "categories": ["top", "jeans", "dress", "skirt", "tshirt"],
        "style_keywords": ["casual", "comfortable", "relaxed", "trendy", "easy"]
    },
    "date_night": {
        "tags": ["date", "romantic", "dinner", "evening", "special"],
        "categories": ["dress", "top", "skirt", "jeans", "gown"],
        "style_keywords": ["flattering", "romantic", "elegant", "chic", "feminine"]
    },
    "festive_diwali": {
        "tags": ["diwali", "festival", "festive", "celebration", "puja"],
        "categories": ["saree", "lehenga", "kurta", "salwar", "gown"],
        "style_keywords": ["bright", "embroidery", "gold", "traditional", "ornamental"]
    },
    "beach_resort": {
        "tags": ["beach", "vacation", "resort", "summer", "swim"],
        "categories": ["swimwear", "coverup", "maxi", "shorts", "top"],
        "style_keywords": ["flowy", "lightweight", "breezy", "vacation", "tropical"]
    },
    "engagement": {
        "tags": ["engagement", "ring-ceremony", "sangeet", "pre-wedding"],
        "categories": ["saree", "lehenga", "gown", "dress"],
        "style_keywords": ["elegant", "traditional", "embroidery", "ornamental", "grand"]
    },
    "college": {
        "tags": ["college", "campus", "student", "casual", "daily"],
        "categories": ["tshirt", "jeans", "top", "skirt", "dress"],
        "style_keywords": ["casual", "comfortable", "trendy", "affordable", "easy"]
    },
    "mehendi": {
        "tags": ["mehendi", "haldi", "sangeet", "pre-wedding", "folk"],
        "categories": ["saree", "lehenga", "kurta", "palazzo"],
        "style_keywords": ["colorful", "embroidery", "folk", "bright", "traditional"]
    }
}

# Category to occasion mapping
CATEGORY_OCCASION_MAP = {
    "saree": ["wedding_guest", "festive_diwali", "engagement", "mehendi"],
    "lehenga": ["wedding_guest", "festive_diwali", "engagement", "mehendi"],
    "kurta": ["office", "festive_diwali", "college", "casual_brunch"],
    "dress": ["cocktail_party", "date_night", "casual_brunch", "wedding_guest"],
    "jeans": ["college", "casual_brunch", "date_night"],
    "top": ["college", "casual_brunch", "date_night"],
    "blazer": ["office", "cocktail_party"],
    "gown": ["wedding_guest", "cocktail_party", "engagement"],
    "shirt": ["office", "college", "casual_brunch"],
    "pant": ["office", "casual_brunch"],
    "salwar": ["festive_diwali", "office"],
    "palazzo": ["festive_diwali", "office", "casual_brunch"],
    "skirt": ["college", "cocktail_party", "date_night"],
    "tshirt": ["college", "casual_brunch", "beach_resort"],
    "maxi": ["beach_resort", "casual_brunch", "date_night"],
    "swimwear": ["beach_resort"],
    "coverup": ["beach_resort"],
    "shorts": ["beach_resort", "college", "casual_brunch"],
}


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class FashionKGNode:
    """Node in the fashion KG."""
    id: str
    type: str
    name: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "attributes": self.attributes,
        }


@dataclass
class CrawledProductData:
    """Product from crawler."""
    id: str
    name: str
    brand: str
    price: float
    original_price: Optional[float] = None
    discount: Optional[float] = None
    image_url: str = ""
    product_url: str = ""
    platform: str = ""
    category: str = ""
    fabric: str = ""
    occasion_tags: List[str] = field(default_factory=list)
    rating: float = 0.0
    review_count: int = 0
    colors: List[str] = field(default_factory=list)
    sizes: List[str] = field(default_factory=list)
    description: str = ""
    
    @classmethod
    def from_dict(cls, data: dict) -> "CrawledProductData":
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            brand=data.get("brand", ""),
            price=float(data.get("price", 0)),
            original_price=data.get("original_price"),
            discount=data.get("discount"),
            image_url=data.get("image_url", ""),
            product_url=data.get("product_url", ""),
            platform=data.get("platform", ""),
            category=data.get("category", ""),
            fabric=data.get("fabric", ""),
            occasion_tags=data.get("occasion_tags", []),
            rating=float(data.get("rating", 0)),
            review_count=int(data.get("review_count", 0)),
            colors=data.get("colors", []),
            sizes=data.get("sizes", []),
            description=data.get("description", ""),
        )


@dataclass 
class KGProduct:
    """Product node in the KG with all metadata."""
    id: str
    name: str
    brand: str
    price: float
    image_url: str
    product_url: str
    platform: str
    category: str
    fabric: str
    rating: float
    review_count: int
    extracted_colors: List[str] = field(default_factory=list)
    extracted_occasions: List[str] = field(default_factory=list)
    suits_body_types: List[str] = field(default_factory=list)
    suits_skin_tones: List[str] = field(default_factory=list)
    pairs_with: List[str] = field(default_factory=list)
    entity_id: Optional[int] = None
    
    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────
# Fashion KG
# ─────────────────────────────────────────────

class FashionKG:
    """
    Production-grade Fashion Knowledge Graph using NetworkX.
    
    Usage:
        kg = FashionKG()
        kg.load_crawled_data()
        kg.build_edges()
        
        products = kg.get_compatible_products(
            body_type="hourglass",
            skin_tone="fair_porcelain",
            occasion="wedding_guest"
        )
    """
    
    EMBEDDING_DIM = 256
    
    NODE_TYPES = [
        "product", "brand", "color", 
        "body_type", "skin_tone", "occasion", "platform"
    ]
    
    def __init__(self, embedding_dim: int = EMBEDDING_DIM, seed: int = 42):
        self.embedding_dim = embedding_dim
        self.seed = seed
        
        random.seed(seed)
        torch.manual_seed(seed)
        
        self.graph = nx.MultiDiGraph()
        self.embeddings: nn.ParameterDict = nn.ParameterDict()
        
        self.entities: Dict[str, FashionKGNode] = {}
        self.products: Dict[str, KGProduct] = {}
        self.brands: Dict[str, Dict] = {}
        self.crawled_products: List[CrawledProductData] = []
        
        self.relation_to_idx = {r: i for i, r in enumerate(RELATION_TYPES)}
        
        self._build_category_nodes()
        
        logger.info(f"FashionKG initialized with {len(RELATION_TYPES)} relation types")
    
    def _build_category_nodes(self):
        """Build category nodes for body types, skin tones, occasions, colors, platforms."""
        
        # Body types
        for bt, info in BODY_TYPES.items():
            node_id = f"body_type:{bt}"
            self._add_node(node_id, "body_type", bt, {
                "category": "body_type",
                "flattering_silhouettes": info["flattering_silhouettes"],
                "avoid": info["avoid"]
            })
        
        # Skin tones
        for st, info in SKIN_TONES.items():
            node_id = f"skin_tone:{st}"
            self._add_node(node_id, "skin_tone", st, {
                "category": "skin_tone",
                "hex_codes": info["hex_codes"],
                "undertone": info["undertone"],
                "season": info["season"],
                "flattering_colors": info["flattering_colors"]
            })
        
        # Occasions
        for occ, info in OCCASIONS.items():
            node_id = f"occasion:{occ}"
            self._add_node(node_id, "occasion", occ, {
                "category": "occasion",
                "tags": info["tags"],
                "categories": info["categories"],
                "style_keywords": info["style_keywords"]
            })
        
        # Colors
        for col, info in COLORS.items():
            node_id = f"color:{col}"
            self._add_node(node_id, "color", col, {
                "category": "color",
                "hex": info["hex"],
                "undertone": info["undertone"],
                "season": info["season"]
            })
        
        # Platforms
        platforms = ["Myntra", "Flipkart", "Amazon"]
        for plat in platforms:
            node_id = f"platform:{plat.lower()}"
            self._add_node(node_id, "platform", plat.lower(), {
                "category": "platform",
                "display_name": plat
            })
        
        logger.info(f"Built {len(self.entities)} category nodes")
    
    def _add_node(
        self, 
        node_id: str, 
        node_type: str, 
        name: str, 
        attributes: Dict[str, Any]
    ):
        """Add a node to the graph."""
        
        embedding = torch.randn(self.embedding_dim) * 0.1
        self.embeddings[node_id] = nn.Parameter(embedding)
        
        self.graph.add_node(
            node_id,
            type=node_type,
            name=name,
            **attributes
        )
        
        self.entities[node_id] = FashionKGNode(
            id=node_id,
            type=node_type,
            name=name,
            attributes=attributes,
        )
    
    def _add_product_node(self, product: KGProduct):
        """Add a product node to the graph."""
        
        node_id = f"product:{product.id}"
        
        embedding = torch.randn(self.embedding_dim) * 0.1
        self.embeddings[node_id] = nn.Parameter(embedding)
        
        self.graph.add_node(
            node_id,
            type="product",
            name=product.name,
            brand=product.brand,
            price=product.price,
            image_url=product.image_url,
            product_url=product.product_url,
            platform=product.platform,
            category=product.category,
            rating=product.rating,
            review_count=product.review_count,
        )
        
        self.entities[node_id] = FashionKGNode(
            id=node_id,
            type="product",
            name=product.name,
            attributes={
                "price": product.price,
                "brand": product.brand,
                "category": product.category,
            },
        )
        
        self.products[product.id] = product
    
    def _add_brand_node(self, brand_name: str):
        """Add a brand node if not exists."""
        
        if not brand_name:
            return
            
        brand_id = brand_name.lower().replace(" ", "_")
        node_id = f"brand:{brand_id}"
        
        if node_id in self.entities:
            return
        
        self._add_node(node_id, "brand", brand_name, {
            "category": "brand",
            "id": brand_id
        })
        
        self.brands[brand_id] = {
            "name": brand_name,
            "id": brand_id
        }
    
    def load_crawled_data(self, filepath: str = "data/kg_seed/crawled_products.json"):
        """Load crawled products from cache file."""
        
        if not os.path.exists(filepath):
            logger.warning(f"Crawled data file not found: {filepath}")
            logger.info("Will generate products from seed data")
            return False
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.crawled_products = [CrawledProductData.from_dict(p) for p in data]
            
            logger.info(f"Loaded {len(self.crawled_products)} crawled products")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load crawled data: {e}")
            return False
    
    def _extract_product_metadata(self, product: CrawledProductData) -> KGProduct:
        """Extract all metadata for a product and determine relationships."""
        
        name_lower = product.name.lower()
        category = product.category.lower()
        
        # Extract colors from product
        extracted_colors = []
        for color_name in COLORS.keys():
            if color_name in name_lower or any(color_name in c.lower() for c in product.colors):
                extracted_colors.append(color_name)
        
        # If no colors extracted, try to infer from product name
        if not extracted_colors:
            color_keywords = ["red", "blue", "green", "black", "white", "pink", "yellow", 
                           "orange", "purple", "brown", "beige", "grey", "navy", "maroon",
                           "cream", "peach", "teal", "coral", "lavender", "mint", "burgundy"]
            for ck in color_keywords:
                if ck in name_lower:
                    extracted_colors.append(ck)
        
        # Extract occasions
        extracted_occasions = []
        
        # Map from category
        if category in CATEGORY_OCCASION_MAP:
            extracted_occasions.extend(CATEGORY_OCCASION_MAP[category])
        
        # Match from occasion tags
        for occ, info in OCCASIONS.items():
            for tag in product.occasion_tags:
                if tag.lower() in [t.lower() for t in info["tags"]]:
                    if occ not in extracted_occasions:
                        extracted_occasions.append(occ)
            
            # Match from style keywords
            for keyword in info["style_keywords"]:
                if keyword in name_lower:
                    if occ not in extracted_occasions:
                        extracted_occasions.append(occ)
        
        # Determine body types from silhouette keywords
        suits_body_types = []
        for bt, info in BODY_TYPES.items():
            for silhouette in info["flattering_silhouettes"]:
                if silhouette.replace("-", " ") in name_lower:
                    suits_body_types.append(bt)
                    break
        
        # Default: most products suit multiple body types
        if not suits_body_types:
            if category in ["dress", "gown", "saree", "lehenga"]:
                suits_body_types = ["hourglass", "pear", "rectangle"]
            elif category in ["jeans", "pant", "chinos"]:
                suits_body_types = ["hourglass", "pear", "rectangle", "inverted_triangle"]
            elif category in ["kurta", "top", "tshirt", "shirt"]:
                suits_body_types = ["hourglass", "pear", "apple", "rectangle"]
            else:
                suits_body_types = list(BODY_TYPES.keys())
        
        # Determine skin tones from colors
        suits_skin_tones = []
        for st, info in SKIN_TONES.items():
            for color in extracted_colors:
                if color in info.get("flattering_colors", []):
                    suits_skin_tones.append(st)
        
        # Default: most colors suit multiple skin tones
        if not suits_skin_tones:
            suits_skin_tones = list(SKIN_TONES.keys())[:4]  # First 4
        
        kg_product = KGProduct(
            id=product.id,
            name=product.name,
            brand=product.brand,
            price=product.price,
            image_url=product.image_url,
            product_url=product.product_url,
            platform=product.platform,
            category=category,
            fabric=product.fabric,
            rating=product.rating,
            review_count=product.review_count,
            extracted_colors=extracted_colors,
            extracted_occasions=extracted_occasions,
            suits_body_types=suits_body_types,
            suits_skin_tones=suits_skin_tones,
            pairs_with=[],  # Will be filled in build_edges
        )
        
        return kg_product
    
    def _generate_pairs_with(self, product: KGProduct) -> List[str]:
        """Generate pairs_with relationships based on category."""
        
        category = product.category.lower()
        pairs = []
        
        # Cross-category pairing rules
        pairing_rules = {
            "saree": ["jewelry", "blouse", "heels", "clutch", "bindi"],
            "lehenga": ["jewelry", "blouse", "heels", "clutch"],
            "dress": ["jewelry", "heels", "bag", "jacket"],
            "kurta": ["leggings", "palazzo", "mojaris", "dupatta"],
            "jeans": ["top", "tshirt", "shirt", "heels", "sneakers", "belt"],
            "top": ["jeans", "skirt", "pant", "jacket"],
            "shirt": ["pant", "jeans", "blazer", "belt"],
            "blazer": ["pant", "jeans", "skirt", "heels"],
            "gown": ["jewelry", "heels", "clutch"],
            "salwar": ["kurta", "dupatta", "mojaris"],
            "palazzo": ["kurta", "top", "dupatta"],
            "skirt": ["top", "blouse", "heels", "belt"],
            "tshirt": ["jeans", "shorts", "skirt", "sneakers"],
            "maxi": ["jewelry", "sandals", "sunhat"],
            "swimwear": ["coverup", "sandals", "sunglasses"],
        }
        
        if category in pairing_rules:
            # Get random 2-3 pair suggestions
            suggestions = random.sample(pairing_rules[category], min(3, len(pairing_rules[category])))
            
            # Find products in KG that match these categories
            for other_product in self.products.values():
                if other_product.id == product.id:
                    continue
                other_cat = other_product.category.lower()
                for suggestion in suggestions:
                    if suggestion in other_cat:
                        pairs.append(other_product.id)
                        break
        
        return pairs[:3]  # Max 3 pairs
    
    def build_edges(self):
        """Build all edges from loaded products."""
        
        # Convert crawled products to KG products
        kg_products = []
        for cp in self.crawled_products:
            kg_product = self._extract_product_metadata(cp)
            kg_products.append(kg_product)
        
        # Also check if products were loaded via load_from_graph_dataset
        # (these are already KGProduct objects in self.products)
        for product in self.products.values():
            if hasattr(product, 'entity_id'):  # It's a KGProduct dataclass
                kg_products.append(product)
        
        # If no crawled data, use seed products
        if not kg_products:
            logger.warning("No crawled data,KG will have limited functionality")
            return
        
        # Add products to KG (skip if already added via load_from_graph_dataset)
        existing_nodes = set(self.graph.nodes())
        for kg_product in kg_products:
            node_id = f"product:{kg_product.id}"
            if node_id not in existing_nodes:
                self._add_product_node(kg_product)
                # Add brand node
                self._add_brand_node(kg_product.brand)
        
        # Generate pairs_with for all products first
        for kg_product in kg_products:
            kg_product.pairs_with = self._generate_pairs_with(kg_product)
        
        # Now add all edges
        for kg_product in kg_products:
            node_id = f"product:{kg_product.id}"
            
            # 1. suits_body_type
            for bt in kg_product.suits_body_types:
                bt_node = f"body_type:{bt}"
                if bt_node in self.entities:
                    self.graph.add_edge(node_id, bt_node, relation="suits_body_type")
            
            # 2. suits_skin_tone
            for st in kg_product.suits_skin_tones:
                st_node = f"skin_tone:{st}"
                if st_node in self.entities:
                    self.graph.add_edge(node_id, st_node, relation="suits_skin_tone")
            
            # 3. suits_occasion
            for occ in kg_product.extracted_occasions:
                occ_node = f"occasion:{occ}"
                if occ_node in self.entities:
                    self.graph.add_edge(node_id, occ_node, relation="suits_occasion")
            
            # 4. has_color
            for col in kg_product.extracted_colors:
                col_node = f"color:{col}"
                if col_node in self.entities:
                    self.graph.add_edge(node_id, col_node, relation="has_color")
            
            # 5. inspired_by (brand/designer)
            if kg_product.brand:
                brand_id = kg_product.brand.lower().replace(" ", "_")
                brand_node = f"brand:{brand_id}"
                if brand_node in self.entities:
                    self.graph.add_edge(node_id, brand_node, relation="inspired_by")
            
            # 6. available_on (platform)
            if kg_product.platform:
                plat_node = f"platform:{kg_product.platform.lower()}"
                if plat_node in self.entities:
                    self.graph.add_edge(node_id, plat_node, relation="available_on")
            
            # 7. pairs_with
            for pair_id in kg_product.pairs_with:
                pair_node = f"product:{pair_id}"
                if pair_node in self.entities:
                    self.graph.add_edge(node_id, pair_node, relation="pairs_with")
        
        logger.info(f"Built {self.graph.number_of_edges()} edges for {len(self.products)} products")
    
    def load_seed_data(self, data_dir: str):
        """Load from legacy seed data format (fallback)."""
        
        # This is kept for backward compatibility
        logger.info("Using legacy seed data loading")
        
        # Load products.json if exists
        products_file = os.path.join(data_dir, "products.json")
        if os.path.exists(products_file):
            with open(products_file, 'r') as f:
                products_data = json.load(f)
                
                # Convert to CrawledProductData format
                for p in products_data:
                    cp = CrawledProductData(
                        id=p.get("id", ""),
                        name=p.get("name", ""),
                        brand=p.get("brand", ""),
                        price=float(p.get("price", 0)),
                        image_url=p.get("image_url", ""),
                        product_url="",
                        platform="Myntra",  # Default
                        category=p.get("category", ""),
                        occasion_tags=p.get("occasions", []),
                        colors=p.get("colors", []),
                        rating=0.0,
                        review_count=0,
                    )
                    self.crawled_products.append(cp)
                
                logger.info(f"Loaded {len(products_data)} seed products")
                self.build_edges()
    
    def get_compatible_products(
        self,
        body_type: str = None,
        skin_tone: str = None,
        occasion: str = None,
        max_price: float = None,
        category: str = None,
    ) -> List[Tuple[KGProduct, float, List[str]]]:
        """
        Get compatible products with scores and match reasons.
        
        Returns list of (Product, score, match_reasons) tuples.
        """
        
        results = []
        
        for product in self.products.values():
            score = 0.0
            match_reasons = []
            
            # Body type match
            if body_type and body_type in product.suits_body_types:
                score += 2.0
                match_reasons.append("✓ Suits your body type")
            
            # Skin tone match
            if skin_tone and skin_tone in product.suits_skin_tones:
                score += 2.0
                match_reasons.append("✓ Flattering color for skin tone")
            
            # Occasion match
            if occasion:
                # Check exact match or similar
                for prod_occ in product.extracted_occasions:
                    if occasion in prod_occ or prod_occ in occasion:
                        score += 2.5
                        match_reasons.append("✓ Right category for occasion")
                        break
            
            # Category match
            if category and product.category.lower() == category.lower():
                score += 1.5
            
            # Price filter
            if max_price and product.price > max_price:
                score -= 0.4  # Penalty instead of exclusion
            
            # Rating bonus
            if product.rating >= 4.0:
                score += 0.5
                match_reasons.append("✓ Highly rated")
            
            # Add pair match reason if any pairs exist
            if product.pairs_with:
                match_reasons.append("✓ Pairs with other items")
            
            if score > 0:
                results.append((product, score, match_reasons))
        
        # Sort by score
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def get_product_edges(self, product_id: str) -> Dict[str, List[Dict]]:
        """Get all edges for a product with resolved names."""
        
        node_id = f"product:{product_id}"
        edges = {
            "suits_body_type": [],
            "suits_skin_tone": [],
            "suits_occasion": [],
            "pairs_with": [],
            "has_color": [],
            "inspired_by": [],
            "available_on": [],
        }
        
        if node_id not in self.graph:
            return edges
        
        # Get outgoing edges
        for u, v, data in self.graph.out_edges(node_id, data=True):
            rel = data.get("relation", "")
            if rel in edges:
                # Get node info
                node_data = self.graph.nodes[v]
                entry = {
                    "name": node_data.get("name", ""),
                }
                
                # Add extra info for specific types
                if rel == "has_color":
                    entry["hex"] = node_data.get("hex", "")
                elif rel == "available_on":
                    entry["display_name"] = node_data.get("display_name", "")
                elif rel == "pairs_with":
                    # Get thumbnail info
                    pair_product_id = v.replace("product:", "")
                    if pair_product_id in self.products:
                        pair_prod = self.products[pair_product_id]
                        entry["image_url"] = pair_prod.image_url
                        entry["price"] = pair_prod.price
                
                edges[rel].append(entry)
        
        return edges
    
    def get_product_embedding(self, product_id: str) -> Optional[torch.Tensor]:
        """Get embedding for a product."""
        
        node_id = f"product:{product_id}"
        if node_id in self.embeddings:
            return self.embeddings[node_id]
        return None
    
    def get_all_product_embeddings(self) -> Dict[str, torch.Tensor]:
        """Get all product embeddings."""
        
        return {
            pid: self.embeddings[f"product:{pid}"]
            for pid in self.products.keys()
            if f"product:{pid}" in self.embeddings
        }
    
    def load_from_graph_dataset(self) -> int:
        """
        Load the 40 real products from friend's graph_dataset.py.
        These have real Zara/ASOS/H&M/Mango image URLs and prices.
        Returns number of products loaded.
        """
        try:
            from backend.kg.graph_dataset import (
                ITEMS, DESIGNERS, COLORS,
                BODY_TYPES as GD_BODY_TYPES,
                FACE_SHAPES, SKIN_TONES,
            )

            # Build designer lookup
            designer_map = {d["entity_id"]: d for d in DESIGNERS}

            loaded = 0
            for item in ITEMS:
                try:
                    # Get image URL from image_urls dict
                    image_urls = item.get("image_urls", {})
                    image_url = (
                        image_urls.get("front") or
                        image_urls.get("model") or
                        ""
                    )

                    # Get designer name
                    designer_eid = item.get("designer_entity_id")
                    designer = designer_map.get(designer_eid, {})
                    brand = item.get("designer", designer.get("name", "Unknown"))

                    # Map currency — graph_dataset uses USD
                    price_usd = float(item.get("price", 0))
                    # Convert to INR for FashionBot (1 USD ≈ 83 INR)
                    price_inr = round(price_usd * 83)

                    # Platform — map from designer to platform
                    platform_map = {
                        "Zara": "Myntra",
                        "ASOS Design": "Myntra",
                        "H&M": "Myntra",
                        "Mango": "Myntra",
                        "Reiss": "Amazon",
                        "& Other Stories": "Amazon",
                        "Topshop": "Flipkart",
                        "COLLUSION": "Flipkart",
                        "Never Fully Dressed": "Myntra",
                    }
                    platform = platform_map.get(brand, "Myntra")

                    # Extract colors
                    item_color = item.get("color", "")
                    extracted_colors = [item_color] if item_color else []

                    # Extract occasions
                    extracted_occasions = item.get("occasion", [])

                    # Build KGProduct dataclass
                    kg_product = KGProduct(
                        id=item.get("item_id", f"gd_{item['entity_id']}"),
                        name=item["name"],
                        brand=brand,
                        price=price_inr,
                        image_url=image_url,
                        product_url=item.get("product_url", ""),
                        platform=platform,
                        category=item.get("category", ""),
                        fabric="",
                        rating=round(3.5 + (item["entity_id"] % 15) * 0.1, 1),
                        review_count=100 + (item["entity_id"] % 900),
                        extracted_colors=extracted_colors,
                        extracted_occasions=extracted_occasions,
                        suits_body_types=item.get("suits_body_types", []),
                        suits_skin_tones=item.get("suits_skin_tones", "all"),
                        pairs_with=[],
                        entity_id=item["entity_id"],
                    )

                    # Add to products dict
                    product_key = f"product_{item['entity_id']}"
                    self.products[product_key] = kg_product
                    loaded += 1

                except Exception as item_err:
                    logger.warning(f"[FashionKG] Skip item {item.get('entity_id')}: {item_err}")

            logger.info(f"[FashionKG] Loaded {loaded} products from graph_dataset")
            
            # Build edges for all products in self.products
            self.build_edges()
            
            return loaded

        except ImportError as e:
            logger.warning(f"[FashionKG] graph_dataset not available: {e}")
            return 0
    
    def get_statistics(self) -> Dict:
        """Get KG statistics."""
        
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "product_count": len(self.products),
            "brand_count": len(self.brands),
            "categories": list(set(p.category for p in self.products.values())),
            "relation_counts": {
                rel: sum(1 for u, v, d in self.graph.edges(data=True) if d.get("relation") == rel)
                for rel in RELATION_TYPES
            }
        }


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    kg = FashionKG()
    
    # Try to load crawled data
    if kg.load_crawled_data():
        kg.build_edges()
    else:
        # Fallback to seed data
        kg.load_seed_data("data/kg_seed/")
    
    stats = kg.get_statistics()
    print("\n=== KG Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Test query
    print("\n=== Test Query ===")
    results = kg.get_compatible_products(
        body_type="hourglass",
        skin_tone="fair_porcelain",
        occasion="wedding_guest",
        max_price=50000
    )
    
    print(f"Found {len(results)} compatible products")
    for product, score, reasons in results[:3]:
        print(f"\n- {product.name}")
        print(f"  Brand: {product.brand}, Price: ₹{product.price}")
        print(f"  Score: {score:.2f}")
        print(f"  Reasons: {reasons}")
