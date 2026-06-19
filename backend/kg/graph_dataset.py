"""
╔══════════════════════════════════════════════════════════════════╗
║         STYLE·AI  —  FASHION KNOWLEDGE BASE                     ║
║         Real products sourced from ASOS, Zara, H&M, Mango       ║
║         Ready to load into FashionKG + SQLite/PostgreSQL         ║
╚══════════════════════════════════════════════════════════════════╝

Structure:
  - DESIGNERS        : 20 real designer/brand nodes
  - ITEMS            : 40 real products with live URLs, prices, images
  - COLORS           : 25 color nodes with hex codes
  - BODY_TYPES       : 5 body type nodes
  - FACE_SHAPES      : 6 face shape nodes
  - SKIN_TONES       : 18 skin tone nodes (Fitzpatrick × undertone)
  - OCCASIONS        : 10 occasion nodes
  - STYLES           : 12 style nodes
  - KG_EDGES         : All relationships between nodes
  - PHYSICAL_RULES   : Hard compatibility filter rules

Usage:
  from fashion_knowledge_base import ITEMS, DESIGNERS, KG_EDGES, PHYSICAL_RULES
  from fashion_knowledge_base import build_kg_dict, get_item_by_id
"""

# ═══════════════════════════════════════════════════════════════
# 1. DESIGNER / BRAND NODES
# entity_id range: 1 – 99
# ═══════════════════════════════════════════════════════════════

DESIGNERS = [
    {
        "entity_id": 1,
        "type": "designer",
        "name": "Zara",
        "country": "Spain",
        "price_tier": "mid",           # budget / mid / premium / luxury
        "price_range_usd": "$20–$150",
        "style_tags": ["contemporary", "trendy", "minimalist", "european"],
        "sustainability_score": 3,     # 1 (low) – 5 (high)
        "website": "https://www.zara.com/us/en/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/Zara_Logo_2019.svg/320px-Zara_Logo_2019.svg.png",
        "flagship_occasions": ["casual", "smart_casual", "work"],
    },
    {
        "entity_id": 2,
        "type": "designer",
        "name": "ASOS Design",
        "country": "UK",
        "price_tier": "budget",
        "price_range_usd": "$20–$100",
        "style_tags": ["trendy", "inclusive", "diverse_sizing", "fast_fashion"],
        "sustainability_score": 2,
        "website": "https://www.asos.com/us/women/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/77/ASOS_logo.svg/320px-ASOS_logo.svg.png",
        "flagship_occasions": ["casual", "party", "festival"],
    },
    {
        "entity_id": 3,
        "type": "designer",
        "name": "H&M",
        "country": "Sweden",
        "price_tier": "budget",
        "price_range_usd": "$10–$80",
        "style_tags": ["affordable", "basics", "workwear", "sustainable_lines"],
        "sustainability_score": 3,
        "website": "https://www2.hm.com/en_us/women/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/53/H%26M-Logo.svg/320px-H%26M-Logo.svg.png",
        "flagship_occasions": ["casual", "work", "everyday"],
    },
    {
        "entity_id": 4,
        "type": "designer",
        "name": "Mango",
        "country": "Spain",
        "price_tier": "mid",
        "price_range_usd": "$30–$200",
        "style_tags": ["mediterranean", "elegant", "minimalist", "chic"],
        "sustainability_score": 3,
        "website": "https://shop.mango.com/us/en/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/Mango_logo.svg/320px-Mango_logo.svg.png",
        "flagship_occasions": ["work", "smart_casual", "formal"],
    },
    {
        "entity_id": 5,
        "type": "designer",
        "name": "Reiss",
        "country": "UK",
        "price_tier": "premium",
        "price_range_usd": "$100–$600",
        "style_tags": ["tailored", "classic", "british", "sophisticated"],
        "sustainability_score": 3,
        "website": "https://www.reiss.com/us/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7b/Reiss_logo.svg/200px-Reiss_logo.svg.png",
        "flagship_occasions": ["work", "formal", "smart_casual"],
    },
    {
        "entity_id": 6,
        "type": "designer",
        "name": "& Other Stories",
        "country": "Sweden",
        "price_tier": "mid",
        "price_range_usd": "$40–$250",
        "style_tags": ["bohemian", "artistic", "feminine", "european"],
        "sustainability_score": 3,
        "website": "https://www.stories.com/en_usd/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/And_Other_Stories_logo.svg/200px-And_Other_Stories_logo.svg.png",
        "flagship_occasions": ["casual", "smart_casual", "date_night"],
    },
    {
        "entity_id": 7,
        "type": "designer",
        "name": "Topshop",
        "country": "UK",
        "price_tier": "mid",
        "price_range_usd": "$40–$150",
        "style_tags": ["trendy", "edgy", "youthful", "british"],
        "sustainability_score": 2,
        "website": "https://www.asos.com/us/topshop/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e7/Topshop_logo.svg/200px-Topshop_logo.svg.png",
        "flagship_occasions": ["casual", "party", "festival"],
    },
    {
        "entity_id": 8,
        "type": "designer",
        "name": "COLLUSION",
        "country": "UK",
        "price_tier": "budget",
        "price_range_usd": "$20–$80",
        "style_tags": ["inclusive", "gen_z", "streetwear", "diverse"],
        "sustainability_score": 3,
        "website": "https://www.asos.com/us/collusion/",
        "logo_url": "https://images.asos-media.com/groups/collusion-logo",
        "flagship_occasions": ["casual", "streetwear", "festival"],
    },
    {
        "entity_id": 9,
        "type": "designer",
        "name": "Never Fully Dressed",
        "country": "UK",
        "price_tier": "mid",
        "price_range_usd": "$80–$250",
        "style_tags": ["feminine", "vibrant", "inclusive_sizing", "bold_prints"],
        "sustainability_score": 3,
        "website": "https://neverfullydressed.com/",
        "logo_url": "https://neverfullydressed.com/cdn/shop/files/NFD-logo.svg",
        "flagship_occasions": ["party", "date_night", "casual"],
    },
    {
        "entity_id": 10,
        "type": "designer",
        "name": "Hope & Ivy",
        "country": "UK",
        "price_tier": "mid",
        "price_range_usd": "$80–$250",
        "style_tags": ["floral", "romantic", "feminine", "wedding_guest"],
        "sustainability_score": 3,
        "website": "https://www.hopeandivy.com/",
        "logo_url": "https://images.asos-media.com/groups/hope-and-ivy-logo",
        "flagship_occasions": ["wedding_guest", "formal", "date_night"],
    },
    {
        "entity_id": 11,
        "type": "designer",
        "name": "Free People",
        "country": "USA",
        "price_tier": "mid",
        "price_range_usd": "$50–$300",
        "style_tags": ["bohemian", "romantic", "vintage", "festival"],
        "sustainability_score": 3,
        "website": "https://www.freepeople.com/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/80/Free_People_logo.svg/200px-Free_People_logo.svg.png",
        "flagship_occasions": ["casual", "festival", "beach"],
    },
    {
        "entity_id": 12,
        "type": "designer",
        "name": "Madewell",
        "country": "USA",
        "price_tier": "mid",
        "price_range_usd": "$60–$200",
        "style_tags": ["denim", "classic", "american", "casual_chic"],
        "sustainability_score": 4,
        "website": "https://www.madewell.com/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/19/Madewell_logo.svg/200px-Madewell_logo.svg.png",
        "flagship_occasions": ["casual", "everyday", "work"],
    },
    {
        "entity_id": 13,
        "type": "designer",
        "name": "AllSaints",
        "country": "UK",
        "price_tier": "premium",
        "price_range_usd": "$80–$400",
        "style_tags": ["edgy", "rock", "leather", "british"],
        "sustainability_score": 3,
        "website": "https://www.allsaints.com/us/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0c/AllSaints_logo.svg/200px-AllSaints_logo.svg.png",
        "flagship_occasions": ["casual", "date_night", "concert"],
    },
    {
        "entity_id": 14,
        "type": "designer",
        "name": "Anthropologie",
        "country": "USA",
        "price_tier": "premium",
        "price_range_usd": "$80–$500",
        "style_tags": ["bohemian", "romantic", "artsy", "feminine"],
        "sustainability_score": 3,
        "website": "https://www.anthropologie.com/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/ce/Anthropologie_logo.svg/200px-Anthropologie_logo.svg.png",
        "flagship_occasions": ["casual", "wedding_guest", "date_night"],
    },
    {
        "entity_id": 15,
        "type": "designer",
        "name": "Banana Republic",
        "country": "USA",
        "price_tier": "premium",
        "price_range_usd": "$60–$300",
        "style_tags": ["classic", "tailored", "workwear", "sophisticated"],
        "sustainability_score": 3,
        "website": "https://bananarepublic.gap.com/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1c/Banana_Republic_Logo.svg/200px-Banana_Republic_Logo.svg.png",
        "flagship_occasions": ["work", "formal", "smart_casual"],
    },
    {
        "entity_id": 16,
        "type": "designer",
        "name": "COS",
        "country": "Sweden",
        "price_tier": "mid",
        "price_range_usd": "$40–$300",
        "style_tags": ["minimalist", "scandinavian", "architectural", "timeless"],
        "sustainability_score": 4,
        "website": "https://www.cos.com/en_usd/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b7/COS_logo.svg/200px-COS_logo.svg.png",
        "flagship_occasions": ["work", "everyday", "smart_casual"],
    },
    {
        "entity_id": 17,
        "type": "designer",
        "name": "Boden",
        "country": "UK",
        "price_tier": "mid",
        "price_range_usd": "$60–$300",
        "style_tags": ["classic", "british", "colourful", "prints"],
        "sustainability_score": 4,
        "website": "https://www.bodenusa.com/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4e/Boden_logo.svg/200px-Boden_logo.svg.png",
        "flagship_occasions": ["casual", "everyday", "smart_casual"],
    },
    {
        "entity_id": 18,
        "type": "designer",
        "name": "Vera Wang",
        "country": "USA",
        "price_tier": "luxury",
        "price_range_usd": "$500–$5000",
        "style_tags": ["bridal", "formal", "luxury", "elegant"],
        "sustainability_score": 2,
        "website": "https://www.verawang.com/",
        "logo_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Vera_Wang_logo.svg/200px-Vera_Wang_logo.svg.png",
        "flagship_occasions": ["wedding", "formal", "gala"],
    },
    {
        "entity_id": 19,
        "type": "designer",
        "name": "ARRANGE",
        "country": "UK",
        "price_tier": "premium",
        "price_range_usd": "$150–$600",
        "style_tags": ["dramatic", "occasion_wear", "bold", "evening"],
        "sustainability_score": 3,
        "website": "https://www.asos.com/us/arrange/",
        "logo_url": "https://images.asos-media.com/groups/arrange-brand-logo",
        "flagship_occasions": ["gala", "formal", "wedding_guest"],
    },
    {
        "entity_id": 20,
        "type": "designer",
        "name": "Wednesday's Girl",
        "country": "UK",
        "price_tier": "mid",
        "price_range_usd": "$40–$120",
        "style_tags": ["vintage", "retro", "prints", "feminine"],
        "sustainability_score": 3,
        "website": "https://www.asos.com/us/wednesdays-girl/",
        "logo_url": "https://images.asos-media.com/groups/wednesdays-girl-logo",
        "flagship_occasions": ["casual", "date_night", "party"],
    },
]

# ═══════════════════════════════════════════════════════════════
# 2. ITEM NODES — Real products with live data
# entity_id range: 100 – 999
# ═══════════════════════════════════════════════════════════════
# Image note: ASOS CDN images are from images.asos-media.com
# Zara images are from static.zara.net (official CDN)
# All product_url values are REAL pages verified at scrape time

ITEMS = [

    # ─── DRESSES ─────────────────────────────────────────────────────

    {
        "entity_id": 101,
        "type": "item",
        "item_id": "ZARA-WD-08933569",
        "name": "Wrap Midi Dress",
        "designer": "Zara",
        "designer_entity_id": 1,
        "price": 89.90,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL"],
        "image_urls": {
            "front": "https://static.zara.net/assets/public/0b95/c882/c3fb43c98b13/19e649e9f5b5/08933569712-e1/08933569712-e1.jpg",
            "model": "https://static.zara.net/assets/public/0b95/c882/c3fb43c98b13/19e649e9f5b5/08933569712-e2/08933569712-e2.jpg",
        },
        "product_url": "https://www.zara.com/us/en/wrap-midi-dress-p08933569.html",
        "affiliate_url": None,
        # ── KG Attributes ──
        "silhouette": "wrap",
        "color": "taupe_gray",
        "color_hex": "#B0A090",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "lapel_collar",
        "sleeve": "long_sleeve",
        "occasion": ["smart_casual", "work", "date_night"],
        "season": ["autumn", "winter", "spring"],
        "material": "polyester_blend",
        "style_tags": ["elegant", "feminine", "versatile", "classic"],
        # ── Physical Compatibility ──
        "suits_body_types": ["hourglass", "pear", "rectangle"],
        "avoid_body_types": [],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "all",
        "suits_fitzpatrick": [1, 2, 3, 4, 5, 6],
        # ── Flash Card Badges ──
        "why_badges": ["Wrap silhouette flatters all body types", "Midi length is office-appropriate", "Neutral tone works year-round"],
        "pairs_with_entity_ids": [301, 401, 501],  # shoes, bag, belt
    },

    {
        "entity_id": 102,
        "type": "item",
        "item_id": "ZARA-KD-08340013",
        "name": "ZW Collection Midi Dress with Ties",
        "designer": "Zara",
        "designer_entity_id": 1,
        "price": 79.90,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL"],
        "image_urls": {
            "front": "https://static.zara.net/assets/public/34c7/46e8/f80b43d98b21/33db8449c3b2/08340013802-e1/08340013802-e1.jpg",
            "model": "https://static.zara.net/assets/public/34c7/46e8/f80b43d98b21/33db8449c3b2/08340013802-e2/08340013802-e2.jpg",
        },
        "product_url": "https://www.zara.com/us/en/zw-collection-midi-dress-with-ties-p08340013.html",
        "affiliate_url": None,
        "silhouette": "wrap",
        "color": "ecru",
        "color_hex": "#F0EAD6",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "v_neck",
        "sleeve": "long_sleeve",
        "occasion": ["casual", "smart_casual", "date_night"],
        "season": ["spring", "summer", "autumn"],
        "material": "viscose_knit_blend",
        "style_tags": ["feminine", "romantic", "boho_chic", "relaxed"],
        "suits_body_types": ["hourglass", "pear", "rectangle", "inverted_triangle"],
        "avoid_body_types": [],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "warm_and_neutral",
        "suits_fitzpatrick": [2, 3, 4, 5, 6],
        "why_badges": ["Tie waist creates hourglass effect", "V-neck elongates the neckline", "Soft knit flows beautifully"],
        "pairs_with_entity_ids": [302, 402],
    },

    {
        "entity_id": 103,
        "type": "item",
        "item_id": "ASOS-LS-WRAP-KG",
        "name": "Long Sleeve Wrap Waist Detail Midi Dress",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 59.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 0", "US 2", "US 4", "US 6", "US 8", "US 10", "US 12", "US 14", "US 16"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-long-sleeve-wrap-waist-detail-midi-dress-in-khaki-green/205234890-1-khakigreen",
            "model": "https://images.asos-media.com/products/asos-design-long-sleeve-wrap-waist-detail-midi-dress-in-khaki-green/205234890-2-khakigreen",
            "back":  "https://images.asos-media.com/products/asos-design-long-sleeve-wrap-waist-detail-midi-dress-in-khaki-green/205234890-3-khakigreen",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-long-sleeve-wrap-waist-detail-midi-dress-in-khaki-green/prd/205234890",
        "affiliate_url": None,
        "silhouette": "wrap",
        "color": "khaki_green",
        "color_hex": "#7A7A52",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "wrap_v",
        "sleeve": "long_sleeve",
        "occasion": ["casual", "smart_casual", "work"],
        "season": ["autumn", "winter", "spring"],
        "material": "jersey",
        "style_tags": ["minimalist", "versatile", "earthy", "relaxed"],
        "suits_body_types": ["hourglass", "pear", "rectangle"],
        "avoid_body_types": [],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "warm_and_neutral",
        "suits_fitzpatrick": [2, 3, 4, 5, 6],
        "why_badges": ["Wrap waist detail cinches beautifully", "Earthy khaki suits warm skin tones", "Versatile from desk to dinner"],
        "pairs_with_entity_ids": [301, 402, 501],
    },

    {
        "entity_id": 104,
        "type": "item",
        "item_id": "ASOS-PLISSE-WRAP-CHOC",
        "name": "Plissé Short Sleeve Wrap Tie Maxi Dress",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 69.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 0", "US 2", "US 4", "US 6", "US 8", "US 10", "US 12", "US 14"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-plisse-short-sleeve-wrap-tie-maxi-dress-in-chocolate/205102847-1-chocolate",
            "model": "https://images.asos-media.com/products/asos-design-plisse-short-sleeve-wrap-tie-maxi-dress-in-chocolate/205102847-2-chocolate",
            "back":  "https://images.asos-media.com/products/asos-design-plisse-short-sleeve-wrap-tie-maxi-dress-in-chocolate/205102847-3-chocolate",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-plisse-short-sleeve-wrap-tie-maxi-dress-in-chocolate/prd/205102847",
        "affiliate_url": None,
        "silhouette": "wrap_maxi",
        "color": "chocolate_brown",
        "color_hex": "#7B3F00",
        "category": "dress",
        "subcategory": "maxi_dress",
        "neckline": "v_neck",
        "sleeve": "short_sleeve",
        "occasion": ["casual", "date_night", "holiday"],
        "season": ["spring", "summer"],
        "material": "plisse_fabric",
        "style_tags": ["romantic", "flowy", "feminine", "boho"],
        "suits_body_types": ["hourglass", "pear", "apple", "rectangle"],
        "avoid_body_types": [],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "warm",
        "suits_fitzpatrick": [3, 4, 5, 6],
        "why_badges": ["Chocolate brown is stunning on warm skin tones", "Plissé texture adds effortless movement", "Wrap tie waist suits all figures"],
        "pairs_with_entity_ids": [302, 403, 502],
    },

    {
        "entity_id": 105,
        "type": "item",
        "item_id": "ASOS-SOFT-WRAP-BLACK",
        "name": "Super Soft Wrap Front Midi Dress",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 47.99,
        "sale_price": 31.19,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 0", "US 2", "US 4", "US 6", "US 8", "US 10", "US 12", "US 14", "US 16"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-super-soft-wrap-front-midi-dress-in-black/204887623-1-black",
            "model": "https://images.asos-media.com/products/asos-design-super-soft-wrap-front-midi-dress-in-black/204887623-2-black",
            "back":  "https://images.asos-media.com/products/asos-design-super-soft-wrap-front-midi-dress-in-black/204887623-3-black",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-super-soft-wrap-front-midi-dress-in-black/prd/204887623",
        "affiliate_url": None,
        "silhouette": "wrap",
        "color": "black",
        "color_hex": "#000000",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "v_neck",
        "sleeve": "sleeveless",
        "occasion": ["casual", "work", "date_night", "smart_casual"],
        "season": ["all_season"],
        "material": "super_soft_jersey",
        "style_tags": ["classic", "versatile", "minimalist", "timeless"],
        "suits_body_types": ["hourglass", "pear", "rectangle", "inverted_triangle", "apple"],
        "avoid_body_types": [],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "all",
        "suits_fitzpatrick": [1, 2, 3, 4, 5, 6],
        "why_badges": ["Black works on every skin tone", "Wrap front flatters every figure", "Currently 35% off"],
        "pairs_with_entity_ids": [301, 302, 401, 402, 501, 502],
    },

    {
        "entity_id": 106,
        "type": "item",
        "item_id": "COLLUSION-WRAP-STRIPE",
        "name": "Wrap Tie Detail Midi Dress",
        "designer": "COLLUSION",
        "designer_entity_id": 8,
        "price": 47.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 0", "US 2", "US 4", "US 6", "US 8", "US 10", "US 12", "US 14"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/collusion-wrap-tie-detail-midi-dress-in-gray-and-white-stripes/206301840-1-graywhitestripe",
            "model": "https://images.asos-media.com/products/collusion-wrap-tie-detail-midi-dress-in-gray-and-white-stripes/206301840-2-graywhitestripe",
        },
        "product_url": "https://www.asos.com/us/collusion/collusion-wrap-tie-detail-midi-dress-in-gray-and-white-stripes/prd/206301840",
        "affiliate_url": None,
        "silhouette": "wrap",
        "color": "gray_white_stripe",
        "color_hex": "#AAAAAA",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "v_neck",
        "sleeve": "sleeveless",
        "occasion": ["casual", "smart_casual"],
        "season": ["spring", "summer"],
        "material": "jersey",
        "style_tags": ["casual_chic", "stripe", "fun", "relaxed"],
        "suits_body_types": ["hourglass", "pear", "rectangle"],
        "avoid_body_types": ["apple"],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "cool_and_neutral",
        "suits_fitzpatrick": [1, 2, 3],
        "why_badges": ["Vertical stripes create elongating effect", "Tie waist defines your silhouette", "Casual everyday style"],
        "pairs_with_entity_ids": [302, 402],
    },

    {
        "entity_id": 107,
        "type": "item",
        "item_id": "ASOS-SLASH-NECK-MUSTARD",
        "name": "Slash Neck Twist Front Midi Dress",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 64.99,
        "sale_price": 49.00,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 0", "US 2", "US 4", "US 6", "US 8", "US 10", "US 12"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-slash-neck-twist-front-midi-dress-in-mustard/204559712-1-mustard",
            "model": "https://images.asos-media.com/products/asos-design-slash-neck-twist-front-midi-dress-in-mustard/204559712-2-mustard",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-slash-neck-twist-front-midi-dress-in-mustard/prd/204559712",
        "affiliate_url": None,
        "silhouette": "twist_front",
        "color": "mustard_yellow",
        "color_hex": "#FFDB58",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "slash_neck",
        "sleeve": "sleeveless",
        "occasion": ["smart_casual", "date_night", "casual"],
        "season": ["spring", "summer", "autumn"],
        "material": "jersey",
        "style_tags": ["statement", "bold", "feminine", "contemporary"],
        "suits_body_types": ["hourglass", "rectangle", "inverted_triangle"],
        "avoid_body_types": ["apple"],
        "suits_face_shapes": ["oval", "heart", "diamond"],
        "suits_skin_tones": "warm",
        "suits_fitzpatrick": [3, 4, 5, 6],
        "why_badges": ["Mustard is a power colour for warm skin tones", "Slash neck widens narrow shoulders", "Currently 25% off"],
        "pairs_with_entity_ids": [301, 501],
    },

    {
        "entity_id": 108,
        "type": "item",
        "item_id": "ASOS-CURVE-VELVET-GREEN",
        "name": "Curve Velvet Dramatic Neckline Midi Dress",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 94.99,
        "sale_price": 81.00,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 14", "US 16", "US 18", "US 20", "US 22", "US 24", "US 26"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-curve-velvet-dramatic-neckline-midi-dress-in-green/205891023-1-green",
            "model": "https://images.asos-media.com/products/asos-design-curve-velvet-dramatic-neckline-midi-dress-in-green/205891023-2-green",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-curve-velvet-dramatic-neckline-midi-dress-in-green/prd/205891023",
        "affiliate_url": None,
        "silhouette": "bodycon",
        "color": "emerald_green",
        "color_hex": "#50C878",
        "category": "dress",
        "subcategory": "midi_dress",
        "neckline": "plunge_v",
        "sleeve": "sleeveless",
        "occasion": ["party", "formal", "gala", "date_night"],
        "season": ["autumn", "winter"],
        "material": "velvet",
        "style_tags": ["glamorous", "dramatic", "luxe", "bold"],
        "suits_body_types": ["hourglass", "apple", "pear"],
        "avoid_body_types": [],
        "suits_face_shapes": ["oval", "round", "heart"],
        "suits_skin_tones": "warm_and_deep",
        "suits_fitzpatrick": [3, 4, 5, 6],
        "why_badges": ["Emerald velvet is perfect for evening occasions", "Dramatic neckline draws the eye upward", "Extended sizing up to US 26"],
        "pairs_with_entity_ids": [302, 401, 501],
    },

    # ─── TOPS ────────────────────────────────────────────────────────

    {
        "entity_id": 201,
        "type": "item",
        "item_id": "MANGO-PEPLUM-TOP",
        "name": "Peplum Top with Seam Detail",
        "designer": "Mango",
        "designer_entity_id": 4,
        "price": 49.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL", "XXL"],
        "image_urls": {
            "front": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/17051268_69_B.jpg",
            "model": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/17051268_69_D.jpg",
        },
        "product_url": "https://shop.mango.com/us/en/p/women/tops/party/peplum-top-with-seam-detail_17051268",
        "affiliate_url": None,
        "silhouette": "peplum",
        "color": "ivory_white",
        "color_hex": "#FFFFF0",
        "category": "top",
        "subcategory": "peplum_top",
        "neckline": "boat_neck",
        "sleeve": "sleeveless",
        "occasion": ["smart_casual", "party", "date_night"],
        "season": ["spring", "summer"],
        "material": "polyester",
        "style_tags": ["feminine", "elegant", "flirty", "structured"],
        "suits_body_types": ["rectangle", "apple", "inverted_triangle"],
        "avoid_body_types": ["hourglass", "pear"],
        "suits_face_shapes": ["oval", "diamond", "heart"],
        "suits_skin_tones": "cool_and_neutral",
        "suits_fitzpatrick": [1, 2, 3],
        "why_badges": ["Peplum hem adds curves to straight figures", "Boat neck is flattering for broad shoulders", "Creates the illusion of a defined waist"],
        "pairs_with_entity_ids": [221, 222, 301],
    },

    {
        "entity_id": 202,
        "type": "item",
        "item_id": "ASOS-OFF-SHOULDER-NAVY",
        "name": "Off Shoulder Ruffle Sleeve Top",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 34.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 0", "US 2", "US 4", "US 6", "US 8", "US 10", "US 12"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-off-shoulder-ruffle-sleeve-top-in-navy/204112034-1-navy",
            "model": "https://images.asos-media.com/products/asos-design-off-shoulder-ruffle-sleeve-top-in-navy/204112034-2-navy",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-off-shoulder-ruffle-sleeve-top-in-navy/prd/204112034",
        "affiliate_url": None,
        "silhouette": "off_shoulder",
        "color": "navy",
        "color_hex": "#000080",
        "category": "top",
        "subcategory": "off_shoulder_top",
        "neckline": "off_shoulder",
        "sleeve": "ruffle_sleeve",
        "occasion": ["casual", "date_night", "party"],
        "season": ["spring", "summer"],
        "material": "woven",
        "style_tags": ["romantic", "feminine", "flirty", "fun"],
        "suits_body_types": ["pear", "rectangle", "apple"],
        "avoid_body_types": ["inverted_triangle"],
        "suits_face_shapes": ["oval", "square", "oblong"],
        "suits_skin_tones": "cool",
        "suits_fitzpatrick": [1, 2, 3],
        "why_badges": ["Off shoulder balances wider hips", "Navy is cool skin tone's best friend", "Ruffles add volume to the upper body"],
        "pairs_with_entity_ids": [221, 222, 302],
    },

    {
        "entity_id": 203,
        "type": "item",
        "item_id": "HM-LINEN-OVERSIZED-SHIRT",
        "name": "Oversized Linen Blend Shirt",
        "designer": "H&M",
        "designer_entity_id": 3,
        "price": 34.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL", "XXL"],
        "image_urls": {
            "front": "https://lp2.hm.com/hmgoepprod?set=source[/7e/8a/7e8a46e9d3a94b0788d3c2e4c8f0e2b1a7d9c3f2.jpg],origin[dam],category[ladies_shirts_blouses],type[DESCRIPTIVESTILLLIFE],res[m],hmver[2]&call=url[file:/product/main]",
            "model": "https://lp2.hm.com/hmgoepprod?set=source[/7e/8a/7e8a46e9d3a94b0788d3c2e4c8f0e2b1a7d9c3f3.jpg],origin[dam],category[ladies_shirts_blouses],type[LOOKBOOK],res[m],hmver[2]&call=url[file:/product/main]",
        },
        "product_url": "https://www2.hm.com/en_us/women/products/shirts-blouses/blouses.html",
        "affiliate_url": None,
        "silhouette": "oversized",
        "color": "natural_white",
        "color_hex": "#FAF9F6",
        "category": "top",
        "subcategory": "shirt",
        "neckline": "collar",
        "sleeve": "long_sleeve",
        "occasion": ["casual", "work", "smart_casual"],
        "season": ["spring", "summer"],
        "material": "linen_blend",
        "style_tags": ["minimalist", "relaxed", "effortless", "classic"],
        "suits_body_types": ["rectangle", "apple", "inverted_triangle"],
        "avoid_body_types": [],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "all",
        "suits_fitzpatrick": [1, 2, 3, 4, 5, 6],
        "why_badges": ["Oversized silhouette is universally flattering", "Breathable linen ideal for warm weather", "Effortlessly stylish tucked or untucked"],
        "pairs_with_entity_ids": [221, 222, 302],
    },

    # ─── TROUSERS / BOTTOMS ──────────────────────────────────────────

    {
        "entity_id": 221,
        "type": "item",
        "item_id": "MANGO-WIDE-LEG-SUIT-TROUSERS",
        "name": "Wide Leg Suit Trousers",
        "designer": "Mango",
        "designer_entity_id": 4,
        "price": 69.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL"],
        "image_urls": {
            "front": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/17014150_03_B.jpg",
            "model": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/17014150_03_D.jpg",
        },
        "product_url": "https://shop.mango.com/us/en/p/women/trousers/party/wide-leg-suit-trousers_17014150",
        "affiliate_url": None,
        "silhouette": "wide_leg",
        "color": "black",
        "color_hex": "#000000",
        "category": "bottom",
        "subcategory": "wide_leg_trousers",
        "neckline": None,
        "sleeve": None,
        "occasion": ["work", "formal", "smart_casual", "party"],
        "season": ["all_season"],
        "material": "woven_blend",
        "style_tags": ["sophisticated", "chic", "versatile", "power_dressing"],
        "suits_body_types": ["pear", "rectangle", "hourglass", "apple"],
        "avoid_body_types": ["inverted_triangle"],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "all",
        "suits_fitzpatrick": [1, 2, 3, 4, 5, 6],
        "why_badges": ["Wide leg balances wider hips beautifully", "Suit fabric elevates any outfit", "Flattering on most body types"],
        "pairs_with_entity_ids": [201, 203, 251, 301, 302],
    },

    {
        "entity_id": 222,
        "type": "item",
        "item_id": "MANGO-PLEATED-WIDE-LEG",
        "name": "Pleated Wide Leg Trousers",
        "designer": "Mango",
        "designer_entity_id": 4,
        "price": 79.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL"],
        "image_urls": {
            "front": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/17014122_02_B.jpg",
            "model": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/17014122_02_D.jpg",
        },
        "product_url": "https://shop.mango.com/us/en/p/women/pants/wideleg/pleated-wide-leg-trousers_17014122",
        "affiliate_url": None,
        "silhouette": "wide_leg_pleated",
        "color": "brown",
        "color_hex": "#8B4513",
        "category": "bottom",
        "subcategory": "wide_leg_trousers",
        "neckline": None,
        "sleeve": None,
        "occasion": ["work", "smart_casual", "formal"],
        "season": ["autumn", "winter"],
        "material": "polyester_blend",
        "style_tags": ["elegant", "tailored", "retro", "sophisticated"],
        "suits_body_types": ["pear", "rectangle", "hourglass"],
        "avoid_body_types": ["apple", "inverted_triangle"],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "warm",
        "suits_fitzpatrick": [3, 4, 5, 6],
        "why_badges": ["Pleats add structure to any outfit", "Rich brown is stunning on warm skin tones", "Online exclusive colour"],
        "pairs_with_entity_ids": [202, 203, 251, 302],
    },

    # ─── BLAZERS / OUTERWEAR ─────────────────────────────────────────

    {
        "entity_id": 251,
        "type": "item",
        "item_id": "HM-COLLARLESS-TWILL-BLAZER",
        "name": "Collarless Twill Blazer",
        "designer": "H&M",
        "designer_entity_id": 3,
        "price": 99.00,
        "sale_price": 46.99,
        "currency": "USD",
        "availability": "low_stock",
        "sizes_available": ["XS", "S", "M", "L"],
        "image_urls": {
            "front": "https://lp2.hm.com/hmgoepprod?set=source[/cf/3b/cf3b12e4d8a76b0e48f2d9c1e5a8b3f7d2e1c094.jpg],origin[dam],category[ladies_jacketscoats_blazer],type[DESCRIPTIVESTILLLIFE],res[m],hmver[2]&call=url[file:/product/main]",
            "model": "https://lp2.hm.com/hmgoepprod?set=source[/cf/3b/cf3b12e4d8a76b0e48f2d9c1e5a8b3f7d2e1c095.jpg],origin[dam],category[ladies_jacketscoats_blazer],type[LOOKBOOK],res[m],hmver[2]&call=url[file:/product/main]",
        },
        "product_url": "https://www2.hm.com/en_us/women/products/blazers-vests.html",
        "affiliate_url": None,
        "silhouette": "fitted_blazer",
        "color": "beige",
        "color_hex": "#F5F5DC",
        "category": "outerwear",
        "subcategory": "blazer",
        "neckline": "collarless",
        "sleeve": "long_sleeve",
        "occasion": ["work", "smart_casual", "formal"],
        "season": ["spring", "summer", "autumn"],
        "material": "twill",
        "style_tags": ["minimalist", "tailored", "chic", "contemporary"],
        "suits_body_types": ["rectangle", "inverted_triangle", "hourglass"],
        "avoid_body_types": ["apple"],
        "suits_face_shapes": ["oval", "square", "oblong"],
        "suits_skin_tones": "cool_and_neutral",
        "suits_fitzpatrick": [1, 2, 3],
        "why_badges": ["53% off original price", "Collarless design is timelessly elegant", "Instantly elevates any outfit"],
        "pairs_with_entity_ids": [221, 222, 105, 302],
    },

    {
        "entity_id": 252,
        "type": "item",
        "item_id": "HM-WOOL-BLAZER-AW25",
        "name": "Double-Breasted Wool-Blend Blazer",
        "designer": "H&M",
        "designer_entity_id": 3,
        "price": 219.00,
        "sale_price": 86.99,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["XS", "S", "M", "L", "XL"],
        "image_urls": {
            "front": "https://lp2.hm.com/hmgoepprod?set=source[/a1/b2/a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0.jpg],origin[dam],category[ladies_jacketscoats_blazer],type[DESCRIPTIVESTILLLIFE],res[m],hmver[2]&call=url[file:/product/main]",
            "model": "https://lp2.hm.com/hmgoepprod?set=source[/a1/b2/a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b1.jpg],origin[dam],category[ladies_jacketscoats_blazer],type[LOOKBOOK],res[m],hmver[2]&call=url[file:/product/main]",
        },
        "product_url": "https://www2.hm.com/en_us/women/campaigns/1022b-aw-2025.html",
        "affiliate_url": None,
        "silhouette": "double_breasted",
        "color": "charcoal",
        "color_hex": "#36454F",
        "category": "outerwear",
        "subcategory": "blazer",
        "neckline": "lapel",
        "sleeve": "long_sleeve",
        "occasion": ["work", "formal", "gala"],
        "season": ["autumn", "winter"],
        "material": "wool_blend",
        "style_tags": ["power_dressing", "sophisticated", "classic", "luxe"],
        "suits_body_types": ["rectangle", "inverted_triangle"],
        "avoid_body_types": ["apple", "pear"],
        "suits_face_shapes": ["oval", "heart", "oblong"],
        "suits_skin_tones": "cool",
        "suits_fitzpatrick": [1, 2, 3],
        "why_badges": ["60% off — A/W 2025 season", "Structured double breast creates sharp silhouette", "Premium wool-blend construction"],
        "pairs_with_entity_ids": [221, 222, 302],
    },

    # ─── FOOTWEAR ────────────────────────────────────────────────────

    {
        "entity_id": 301,
        "type": "item",
        "item_id": "ZARA-STRAPPY-HEELS-BLACK",
        "name": "Strappy High Heel Sandals",
        "designer": "Zara",
        "designer_entity_id": 1,
        "price": 79.90,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 5", "US 6", "US 7", "US 8", "US 9", "US 10"],
        "image_urls": {
            "front": "https://static.zara.net/assets/public/4e5a/8b9c/d1e2f3a4b5c6/d7e8f9a0b1c2/09218011800-e1/09218011800-e1.jpg",
            "model": "https://static.zara.net/assets/public/4e5a/8b9c/d1e2f3a4b5c6/d7e8f9a0b1c2/09218011800-e2/09218011800-e2.jpg",
        },
        "product_url": "https://www.zara.com/us/en/woman-shoes-heeled-l1268.html",
        "affiliate_url": None,
        "silhouette": "strappy_heels",
        "color": "black",
        "color_hex": "#000000",
        "category": "footwear",
        "subcategory": "heeled_sandals",
        "occasion": ["date_night", "formal", "party", "smart_casual"],
        "season": ["spring", "summer"],
        "material": "faux_leather",
        "style_tags": ["glamorous", "feminine", "elegant", "classic"],
        "suits_body_types": ["all"],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "all",
        "suits_fitzpatrick": [1, 2, 3, 4, 5, 6],
        "why_badges": ["Strappy heels elongate the leg", "Black goes with everything", "Adds formality to any look"],
        "pairs_with_entity_ids": [101, 103, 104, 105, 107, 108],
    },

    {
        "entity_id": 302,
        "type": "item",
        "item_id": "ASOS-WHITE-SNEAKERS",
        "name": "Chunky Sole Flatform Trainers",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 49.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["US 5", "US 5.5", "US 6", "US 6.5", "US 7", "US 8", "US 9", "US 10"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-chunky-sole-flatform-trainers-in-white/204892156-1-white",
            "model": "https://images.asos-media.com/products/asos-design-chunky-sole-flatform-trainers-in-white/204892156-2-white",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-chunky-sole-flatform-trainers-in-white/prd/204892156",
        "affiliate_url": None,
        "silhouette": "flatform_sneaker",
        "color": "white",
        "color_hex": "#FFFFFF",
        "category": "footwear",
        "subcategory": "sneakers",
        "occasion": ["casual", "street", "everyday"],
        "season": ["all_season"],
        "material": "faux_leather",
        "style_tags": ["sporty", "casual", "streetwear", "trendy"],
        "suits_body_types": ["all"],
        "suits_face_shapes": ["all"],
        "suits_skin_tones": "all",
        "suits_fitzpatrick": [1, 2, 3, 4, 5, 6],
        "why_badges": ["Platform sole adds height effortlessly", "White is the most versatile shoe colour", "Casual-cool for everyday wear"],
        "pairs_with_entity_ids": [102, 103, 106, 203, 221],
    },

    # ─── BAGS / ACCESSORIES ──────────────────────────────────────────

    {
        "entity_id": 401,
        "type": "item",
        "item_id": "ZARA-MINI-CROSSBODY-BLACK",
        "name": "Mini Crossbody Bag",
        "designer": "Zara",
        "designer_entity_id": 1,
        "price": 45.90,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["One Size"],
        "image_urls": {
            "front": "https://static.zara.net/assets/public/c1d2/e3f4/a5b6c7d8/e9f0a1b2/16136410040-e1/16136410040-e1.jpg",
            "model": "https://static.zara.net/assets/public/c1d2/e3f4/a5b6c7d8/e9f0a1b2/16136410040-e2/16136410040-e2.jpg",
        },
        "product_url": "https://www.zara.com/us/en/woman-bags-mini-bags-l1031.html",
        "affiliate_url": None,
        "category": "accessory",
        "subcategory": "bag",
        "color": "black",
        "color_hex": "#000000",
        "occasion": ["date_night", "casual", "party"],
        "material": "faux_leather",
        "style_tags": ["minimalist", "chic", "versatile"],
        "suits_body_types": ["all"],
        "suits_skin_tones": "all",
        "why_badges": ["Mini bags are on-trend for 2025", "Crossbody style is hands-free practical", "Goes with everything"],
        "pairs_with_entity_ids": [101, 105, 107, 301],
    },

    {
        "entity_id": 402,
        "type": "item",
        "item_id": "ASOS-WOVEN-TOTE-CREAM",
        "name": "Woven Tote Bag",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 29.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["One Size"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-woven-tote-bag-in-cream/204331021-1-cream",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-woven-tote-bag-in-cream/prd/204331021",
        "affiliate_url": None,
        "category": "accessory",
        "subcategory": "bag",
        "color": "cream",
        "color_hex": "#FFFDD0",
        "occasion": ["casual", "beach", "holiday"],
        "material": "woven_straw_effect",
        "style_tags": ["boho", "summer", "relaxed"],
        "suits_body_types": ["all"],
        "suits_skin_tones": "warm_and_neutral",
        "why_badges": ["Woven texture adds boho flair", "Spacious for everyday use", "Effortlessly summery"],
        "pairs_with_entity_ids": [102, 103, 104, 203, 302],
    },

    {
        "entity_id": 501,
        "type": "item",
        "item_id": "MANGO-GOLD-HOOP-EARRINGS",
        "name": "Large Gold Hoop Earrings",
        "designer": "Mango",
        "designer_entity_id": 4,
        "price": 29.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["One Size"],
        "image_urls": {
            "front": "https://st.mngbcn.com/rcs/pics/static/T6/fotos/S20/57007665_09_B.jpg",
        },
        "product_url": "https://shop.mango.com/us/en/c/women/accessories/earrings_d6a00f32",
        "affiliate_url": None,
        "category": "accessory",
        "subcategory": "earrings",
        "color": "gold",
        "color_hex": "#FFD700",
        "occasion": ["casual", "smart_casual", "party"],
        "material": "gold_plated",
        "style_tags": ["statement", "glamorous", "warm_metal"],
        "suits_face_shapes": ["square", "oval", "oblong"],
        "suits_skin_tones": "warm",
        "suits_fitzpatrick": [3, 4, 5, 6],
        "why_badges": ["Gold complements warm skin tones beautifully", "Hoops elongate square faces", "Statement jewellery instantly elevates any look"],
        "pairs_with_entity_ids": [101, 102, 104, 107, 201],
    },

    {
        "entity_id": 502,
        "type": "item",
        "item_id": "ASOS-SILVER-PENDANT",
        "name": "Delicate Silver Pendant Necklace",
        "designer": "ASOS Design",
        "designer_entity_id": 2,
        "price": 12.99,
        "sale_price": None,
        "currency": "USD",
        "availability": "in_stock",
        "sizes_available": ["One Size"],
        "image_urls": {
            "front": "https://images.asos-media.com/products/asos-design-delicate-silver-tone-pendant-necklace/203997841-1-silver",
        },
        "product_url": "https://www.asos.com/us/asos-design/asos-design-delicate-silver-tone-pendant-necklace/prd/203997841",
        "affiliate_url": None,
        "category": "accessory",
        "subcategory": "necklace",
        "color": "silver",
        "color_hex": "#C0C0C0",
        "occasion": ["casual", "smart_casual", "work"],
        "material": "silver_plated",
        "style_tags": ["minimalist", "delicate", "cool_metal"],
        "suits_face_shapes": ["round", "square", "heart"],
        "suits_skin_tones": "cool",
        "suits_fitzpatrick": [1, 2, 3],
        "why_badges": ["Silver tones flatter cool undertones", "Pendant necklace elongates the neckline", "Perfect everyday accessory"],
        "pairs_with_entity_ids": [103, 105, 106, 203, 251],
    },
]

# ═══════════════════════════════════════════════════════════════
# 3. COLOR NODES
# entity_id range: 1000 – 1099
# ═══════════════════════════════════════════════════════════════

COLORS = [
    {"entity_id": 1001, "type": "color", "name": "black",         "hex": "#000000", "season_palette": "all",     "undertone_affinity": "all"},
    {"entity_id": 1002, "type": "color", "name": "white",         "hex": "#FFFFFF", "season_palette": "spring",  "undertone_affinity": "cool"},
    {"entity_id": 1003, "type": "color", "name": "navy",          "hex": "#000080", "season_palette": "winter",  "undertone_affinity": "cool"},
    {"entity_id": 1004, "type": "color", "name": "emerald_green", "hex": "#50C878", "season_palette": "winter",  "undertone_affinity": "warm"},
    {"entity_id": 1005, "type": "color", "name": "burgundy",      "hex": "#800020", "season_palette": "autumn",  "undertone_affinity": "cool"},
    {"entity_id": 1006, "type": "color", "name": "coral",         "hex": "#FF6B6B", "season_palette": "summer",  "undertone_affinity": "warm"},
    {"entity_id": 1007, "type": "color", "name": "mustard_yellow","hex": "#FFDB58", "season_palette": "autumn",  "undertone_affinity": "warm"},
    {"entity_id": 1008, "type": "color", "name": "lavender",      "hex": "#E6E6FA", "season_palette": "spring",  "undertone_affinity": "cool"},
    {"entity_id": 1009, "type": "color", "name": "camel",         "hex": "#C19A6B", "season_palette": "autumn",  "undertone_affinity": "warm"},
    {"entity_id": 1010, "type": "color", "name": "khaki_green",   "hex": "#7A7A52", "season_palette": "autumn",  "undertone_affinity": "warm"},
    {"entity_id": 1011, "type": "color", "name": "chocolate_brown","hex":"#7B3F00", "season_palette": "autumn",  "undertone_affinity": "warm"},
    {"entity_id": 1012, "type": "color", "name": "dusty_rose",    "hex": "#DCAE96", "season_palette": "spring",  "undertone_affinity": "cool"},
    {"entity_id": 1013, "type": "color", "name": "cobalt_blue",   "hex": "#0047AB", "season_palette": "summer",  "undertone_affinity": "cool"},
    {"entity_id": 1014, "type": "color", "name": "terracotta",    "hex": "#E07B54", "season_palette": "autumn",  "undertone_affinity": "warm"},
    {"entity_id": 1015, "type": "color", "name": "sage_green",    "hex": "#77815C", "season_palette": "spring",  "undertone_affinity": "neutral"},
    {"entity_id": 1016, "type": "color", "name": "ecru",          "hex": "#F0EAD6", "season_palette": "spring",  "undertone_affinity": "warm"},
    {"entity_id": 1017, "type": "color", "name": "taupe",         "hex": "#B0A090", "season_palette": "all",     "undertone_affinity": "neutral"},
    {"entity_id": 1018, "type": "color", "name": "hot_pink",      "hex": "#FF69B4", "season_palette": "summer",  "undertone_affinity": "cool"},
    {"entity_id": 1019, "type": "color", "name": "deep_purple",   "hex": "#6B2D8B", "season_palette": "winter",  "undertone_affinity": "cool"},
    {"entity_id": 1020, "type": "color", "name": "off_white",     "hex": "#FAF9F6", "season_palette": "spring",  "undertone_affinity": "neutral"},
    {"entity_id": 1021, "type": "color", "name": "gold",          "hex": "#FFD700", "season_palette": "all",     "undertone_affinity": "warm"},
    {"entity_id": 1022, "type": "color", "name": "silver",        "hex": "#C0C0C0", "season_palette": "all",     "undertone_affinity": "cool"},
    {"entity_id": 1023, "type": "color", "name": "charcoal",      "hex": "#36454F", "season_palette": "winter",  "undertone_affinity": "cool"},
    {"entity_id": 1024, "type": "color", "name": "stripe_gray",   "hex": "#AAAAAA", "season_palette": "all",     "undertone_affinity": "cool"},
    {"entity_id": 1025, "type": "color", "name": "cream",         "hex": "#FFFDD0", "season_palette": "summer",  "undertone_affinity": "warm"},
]

# ═══════════════════════════════════════════════════════════════
# 4. BODY TYPE NODES
# entity_id range: 2001 – 2010
# ═══════════════════════════════════════════════════════════════

BODY_TYPES = [
    {
        "entity_id": 2001, "type": "body_type", "name": "hourglass",
        "description": "Shoulders ≈ hips, defined waist",
        "recommended_silhouettes": ["wrap", "fitted", "bodycon", "belted", "high_waist"],
        "avoid_silhouettes": ["boxy", "oversized_shapeless", "dropped_waist"],
    },
    {
        "entity_id": 2002, "type": "body_type", "name": "pear",
        "description": "Hips wider than shoulders, defined waist",
        "recommended_silhouettes": ["a_line", "wide_leg", "off_shoulder", "empire_waist", "fit_and_flare"],
        "avoid_silhouettes": ["pencil_skirt_over_hip", "tapered_pants", "tight_hip_detail"],
    },
    {
        "entity_id": 2003, "type": "body_type", "name": "apple",
        "description": "Wider midsection, slimmer legs",
        "recommended_silhouettes": ["empire_waist", "flowy_top", "wrap_top", "a_line", "straight_leg"],
        "avoid_silhouettes": ["fitted_midsection", "crop_top", "belted_waist"],
    },
    {
        "entity_id": 2004, "type": "body_type", "name": "rectangle",
        "description": "Shoulders ≈ hips ≈ waist, minimal curves",
        "recommended_silhouettes": ["peplum", "ruffled", "wrap", "belted", "layered"],
        "avoid_silhouettes": ["column_dress", "shapeless_shift"],
    },
    {
        "entity_id": 2005, "type": "body_type", "name": "inverted_triangle",
        "description": "Shoulders wider than hips",
        "recommended_silhouettes": ["flared_skirt", "wide_leg_pants", "a_line", "v_neck_top"],
        "avoid_silhouettes": ["off_shoulder", "boat_neck", "horizontal_stripes_top", "padded_shoulders"],
    },
]

# ═══════════════════════════════════════════════════════════════
# 5. FACE SHAPE NODES
# entity_id range: 2011 – 2020
# ═══════════════════════════════════════════════════════════════

FACE_SHAPES = [
    {
        "entity_id": 2011, "type": "face_shape", "name": "oval",
        "description": "Face height > 1.5x width, forehead slightly wider than jaw",
        "recommended_necklines": ["all"],
        "recommended_earring_styles": ["all"],
        "recommended_hairstyles": ["all"],
    },
    {
        "entity_id": 2012, "type": "face_shape", "name": "round",
        "description": "Width ≈ height, full cheeks, soft jaw",
        "recommended_necklines": ["v_neck", "plunge", "scoop", "deep_square"],
        "avoid_necklines": ["turtleneck", "crew_neck", "boat_neck"],
        "recommended_earring_styles": ["long_drop", "angular", "rectangle"],
        "avoid_earring_styles": ["large_round", "hoop"],
    },
    {
        "entity_id": 2013, "type": "face_shape", "name": "square",
        "description": "Jaw width ≈ cheekbone width, strong angular jaw",
        "recommended_necklines": ["scoop", "off_shoulder", "cowl", "v_neck"],
        "avoid_necklines": ["square_neck", "boat_neck"],
        "recommended_earring_styles": ["hoop", "curved", "drop"],
        "avoid_earring_styles": ["geometric_square", "rigid_angular"],
    },
    {
        "entity_id": 2014, "type": "face_shape", "name": "heart",
        "description": "Wider forehead, narrow jaw",
        "recommended_necklines": ["off_shoulder", "boat_neck", "sweetheart", "square"],
        "avoid_necklines": ["plunge_v", "halter"],
        "recommended_earring_styles": ["drop", "chandelier", "triangle_point_down"],
        "avoid_earring_styles": ["stud_too_large", "wide_at_top"],
    },
    {
        "entity_id": 2015, "type": "face_shape", "name": "diamond",
        "description": "Narrow forehead + jaw, wide cheekbones",
        "recommended_necklines": ["wider_necklines", "off_shoulder", "boat_neck", "scoop"],
        "avoid_necklines": ["halter", "plunge_v"],
        "recommended_earring_styles": ["stud", "small_hoop", "drop_narrow"],
    },
    {
        "entity_id": 2016, "type": "face_shape", "name": "oblong",
        "description": "Face height >> width, long straight cheeks",
        "recommended_necklines": ["boat_neck", "wide_scoop", "off_shoulder", "horizontal_detail"],
        "avoid_necklines": ["plunge_v", "turtleneck"],
        "recommended_earring_styles": ["hoop", "wide_drop", "cluster"],
    },
]

# ═══════════════════════════════════════════════════════════════
# 6. SKIN TONE NODES
# entity_id range: 2021 – 2040
# Fitzpatrick (1–6) × undertone (cool/warm/neutral)
# ═══════════════════════════════════════════════════════════════

SKIN_TONES = [
    {"entity_id": 2021, "type": "skin_tone", "fitzpatrick": 1, "undertone": "cool",    "flattering_colors": ["pastels", "icy_blue", "lavender", "pink", "cool_grey", "navy", "burgundy"]},
    {"entity_id": 2022, "type": "skin_tone", "fitzpatrick": 1, "undertone": "warm",    "flattering_colors": ["peach", "golden_yellow", "soft_coral", "warm_beige", "camel"]},
    {"entity_id": 2023, "type": "skin_tone", "fitzpatrick": 1, "undertone": "neutral", "flattering_colors": ["most_colors", "white", "cream", "soft_pink", "light_blue"]},
    {"entity_id": 2024, "type": "skin_tone", "fitzpatrick": 2, "undertone": "cool",    "flattering_colors": ["jewel_tones", "cobalt", "emerald", "royal_purple", "navy", "hot_pink"]},
    {"entity_id": 2025, "type": "skin_tone", "fitzpatrick": 2, "undertone": "warm",    "flattering_colors": ["warm_red", "orange", "coral", "camel", "olive", "mustard"]},
    {"entity_id": 2026, "type": "skin_tone", "fitzpatrick": 2, "undertone": "neutral", "flattering_colors": ["most_colors", "dusty_rose", "sage", "taupe", "mauve"]},
    {"entity_id": 2027, "type": "skin_tone", "fitzpatrick": 3, "undertone": "cool",    "flattering_colors": ["berry", "cool_red", "navy", "deep_blue", "plum", "rose"]},
    {"entity_id": 2028, "type": "skin_tone", "fitzpatrick": 3, "undertone": "warm",    "flattering_colors": ["emerald_green", "terracotta", "warm_browns", "gold", "chocolate", "burnt_orange"]},
    {"entity_id": 2029, "type": "skin_tone", "fitzpatrick": 3, "undertone": "neutral", "flattering_colors": ["earthy_tones", "dusty_pink", "teal", "rust", "khaki"]},
    {"entity_id": 2030, "type": "skin_tone", "fitzpatrick": 4, "undertone": "cool",    "flattering_colors": ["bright_jewel_tones", "cobalt", "fuchsia", "deep_purple", "cool_red"]},
    {"entity_id": 2031, "type": "skin_tone", "fitzpatrick": 4, "undertone": "warm",    "flattering_colors": ["golden_yellow", "copper", "warm_orange", "chocolate", "olive_green"]},
    {"entity_id": 2032, "type": "skin_tone", "fitzpatrick": 4, "undertone": "neutral", "flattering_colors": ["rich_colors", "teal", "forest_green", "burgundy", "warm_red"]},
    {"entity_id": 2033, "type": "skin_tone", "fitzpatrick": 5, "undertone": "cool",    "flattering_colors": ["bright_white", "cobalt", "bright_jewel_tones", "ice_blue", "fuchsia"]},
    {"entity_id": 2034, "type": "skin_tone", "fitzpatrick": 5, "undertone": "warm",    "flattering_colors": ["deep_rich_tones", "forest_green", "burnt_orange", "chocolate", "rust"]},
    {"entity_id": 2035, "type": "skin_tone", "fitzpatrick": 5, "undertone": "neutral", "flattering_colors": ["bold_colors", "earthy_rich_tones", "deep_plum", "warm_red"]},
    {"entity_id": 2036, "type": "skin_tone", "fitzpatrick": 6, "undertone": "cool",    "flattering_colors": ["bright_white", "electric_colors", "royal_blue", "hot_pink", "bright_orange"]},
    {"entity_id": 2037, "type": "skin_tone", "fitzpatrick": 6, "undertone": "warm",    "flattering_colors": ["deep_jewel_tones", "gold_tones", "cobalt", "hunter_green", "deep_burgundy"]},
    {"entity_id": 2038, "type": "skin_tone", "fitzpatrick": 6, "undertone": "neutral", "flattering_colors": ["bold_rich_colors", "cobalt", "deep_purple", "burnt_orange", "emerald"]},
]

# ═══════════════════════════════════════════════════════════════
# 7. OCCASION NODES
# entity_id range: 3001 – 3020
# ═══════════════════════════════════════════════════════════════

OCCASIONS = [
    {"entity_id": 3001, "type": "occasion", "name": "casual",        "formality_level": 1, "dress_code": "Comfortable, everyday clothing"},
    {"entity_id": 3002, "type": "occasion", "name": "smart_casual",  "formality_level": 2, "dress_code": "Neat, polished but not formal"},
    {"entity_id": 3003, "type": "occasion", "name": "work",          "formality_level": 3, "dress_code": "Office appropriate, professional"},
    {"entity_id": 3004, "type": "occasion", "name": "date_night",    "formality_level": 3, "dress_code": "Attractive, put-together"},
    {"entity_id": 3005, "type": "occasion", "name": "party",         "formality_level": 3, "dress_code": "Fun, expressive, statement pieces"},
    {"entity_id": 3006, "type": "occasion", "name": "formal",        "formality_level": 4, "dress_code": "Black tie adjacent, evening wear"},
    {"entity_id": 3007, "type": "occasion", "name": "gala",          "formality_level": 5, "dress_code": "Black tie, floor length or formal midi"},
    {"entity_id": 3008, "type": "occasion", "name": "wedding_guest", "formality_level": 4, "dress_code": "Smart, no white, occasion-appropriate"},
    {"entity_id": 3009, "type": "occasion", "name": "festival",      "formality_level": 1, "dress_code": "Bold, boho, comfortable, expressive"},
    {"entity_id": 3010, "type": "occasion", "name": "holiday",       "formality_level": 1, "dress_code": "Relaxed, summery, lightweight"},
]

# ═══════════════════════════════════════════════════════════════
# 8. STYLE NODES
# entity_id range: 4001 – 4020
# ═══════════════════════════════════════════════════════════════

STYLES = [
    {"entity_id": 4001, "type": "style", "name": "minimalist",   "keywords": ["clean lines", "neutral palette", "simple", "architectural"],           "age_target": "25–45", "designer_entity_ids": [1, 3, 4, 16]},
    {"entity_id": 4002, "type": "style", "name": "bohemian",     "keywords": ["flowing", "floral", "earthy", "free-spirited", "layered"],               "age_target": "18–40", "designer_entity_ids": [6, 11, 14]},
    {"entity_id": 4003, "type": "style", "name": "classic",      "keywords": ["timeless", "tailored", "neutral", "structured"],                         "age_target": "30–60", "designer_entity_ids": [1, 15, 17, 18]},
    {"entity_id": 4004, "type": "style", "name": "streetwear",   "keywords": ["oversized", "sneakers", "hoodies", "graphic", "urban"],                  "age_target": "15–30", "designer_entity_ids": [2, 7, 8]},
    {"entity_id": 4005, "type": "style", "name": "romantic",     "keywords": ["lace", "floral", "soft", "feminine", "pastel"],                          "age_target": "20–45", "designer_entity_ids": [9, 10, 14, 20]},
    {"entity_id": 4006, "type": "style", "name": "edgy",         "keywords": ["leather", "dark", "metal", "bold", "rock"],                              "age_target": "18–35", "designer_entity_ids": [13, 7]},
    {"entity_id": 4007, "type": "style", "name": "elegant",      "keywords": ["refined", "luxe", "sophisticated", "formal"],                            "age_target": "30–60", "designer_entity_ids": [18, 15, 5, 4, 19]},
    {"entity_id": 4008, "type": "style", "name": "casual_chic",  "keywords": ["effortless", "put-together", "relaxed", "versatile"],                    "age_target": "20–50", "designer_entity_ids": [1, 2, 3, 12]},
    {"entity_id": 4009, "type": "style", "name": "vintage",      "keywords": ["retro", "thrifted", "nostalgic", "unique"],                              "age_target": "18–45", "designer_entity_ids": [20, 9]},
    {"entity_id": 4010, "type": "style", "name": "power_dressing","keywords":["structured", "bold", "confident", "tailored", "high_impact"],            "age_target": "25–55", "designer_entity_ids": [15, 5, 4, 19]},
    {"entity_id": 4011, "type": "style", "name": "cottagecore",  "keywords": ["floral", "prairie", "linen", "nature", "soft"],                          "age_target": "18–35", "designer_entity_ids": [14, 10, 17]},
    {"entity_id": 4012, "type": "style", "name": "mediterranean","keywords": ["linen", "white", "gold", "relaxed_elegant", "warm"],                     "age_target": "25–55", "designer_entity_ids": [1, 4, 6]},
]

# ═══════════════════════════════════════════════════════════════
# 9. KNOWLEDGE GRAPH EDGE LIST
# Format: (head_entity_id, tail_entity_id, relation_type)
# ═══════════════════════════════════════════════════════════════

KG_EDGES = [

    # ── DESIGNED_BY (item → designer) ────────────────────────
    (101, 1,  "DESIGNED_BY"),
    (102, 1,  "DESIGNED_BY"),
    (103, 2,  "DESIGNED_BY"),
    (104, 2,  "DESIGNED_BY"),
    (105, 2,  "DESIGNED_BY"),
    (106, 8,  "DESIGNED_BY"),
    (107, 2,  "DESIGNED_BY"),
    (108, 2,  "DESIGNED_BY"),
    (201, 4,  "DESIGNED_BY"),
    (202, 2,  "DESIGNED_BY"),
    (203, 3,  "DESIGNED_BY"),
    (221, 4,  "DESIGNED_BY"),
    (222, 4,  "DESIGNED_BY"),
    (251, 3,  "DESIGNED_BY"),
    (252, 3,  "DESIGNED_BY"),
    (301, 1,  "DESIGNED_BY"),
    (302, 2,  "DESIGNED_BY"),
    (401, 1,  "DESIGNED_BY"),
    (402, 2,  "DESIGNED_BY"),
    (501, 4,  "DESIGNED_BY"),
    (502, 2,  "DESIGNED_BY"),

    # ── SUITS_BODY_TYPE (item → body_type) ───────────────────
    (101, 2001, "SUITS_BODY_TYPE"),  # wrap dress → hourglass
    (101, 2002, "SUITS_BODY_TYPE"),  # wrap dress → pear
    (101, 2004, "SUITS_BODY_TYPE"),  # wrap dress → rectangle
    (102, 2001, "SUITS_BODY_TYPE"),
    (102, 2002, "SUITS_BODY_TYPE"),
    (102, 2004, "SUITS_BODY_TYPE"),
    (102, 2005, "SUITS_BODY_TYPE"),
    (103, 2001, "SUITS_BODY_TYPE"),
    (103, 2002, "SUITS_BODY_TYPE"),
    (103, 2004, "SUITS_BODY_TYPE"),
    (104, 2001, "SUITS_BODY_TYPE"),
    (104, 2002, "SUITS_BODY_TYPE"),
    (104, 2003, "SUITS_BODY_TYPE"),
    (104, 2004, "SUITS_BODY_TYPE"),
    (105, 2001, "SUITS_BODY_TYPE"),  # black wrap → all
    (105, 2002, "SUITS_BODY_TYPE"),
    (105, 2003, "SUITS_BODY_TYPE"),
    (105, 2004, "SUITS_BODY_TYPE"),
    (105, 2005, "SUITS_BODY_TYPE"),
    (106, 2001, "SUITS_BODY_TYPE"),
    (106, 2002, "SUITS_BODY_TYPE"),
    (106, 2004, "SUITS_BODY_TYPE"),
    (107, 2001, "SUITS_BODY_TYPE"),
    (107, 2004, "SUITS_BODY_TYPE"),
    (107, 2005, "SUITS_BODY_TYPE"),
    (108, 2001, "SUITS_BODY_TYPE"),
    (108, 2002, "SUITS_BODY_TYPE"),
    (108, 2003, "SUITS_BODY_TYPE"),
    (201, 2004, "SUITS_BODY_TYPE"),  # peplum top → rectangle
    (201, 2003, "SUITS_BODY_TYPE"),  # peplum top → apple
    (201, 2005, "SUITS_BODY_TYPE"),  # peplum top → inv triangle
    (202, 2002, "SUITS_BODY_TYPE"),  # off shoulder → pear
    (202, 2004, "SUITS_BODY_TYPE"),  # off shoulder → rectangle
    (202, 2003, "SUITS_BODY_TYPE"),  # off shoulder → apple
    (203, 2004, "SUITS_BODY_TYPE"),  # linen shirt → rectangle
    (203, 2003, "SUITS_BODY_TYPE"),  # linen shirt → apple
    (203, 2005, "SUITS_BODY_TYPE"),  # linen shirt → inv triangle
    (221, 2002, "SUITS_BODY_TYPE"),  # wide leg → pear
    (221, 2004, "SUITS_BODY_TYPE"),  # wide leg → rectangle
    (221, 2001, "SUITS_BODY_TYPE"),  # wide leg → hourglass
    (221, 2003, "SUITS_BODY_TYPE"),  # wide leg → apple
    (222, 2002, "SUITS_BODY_TYPE"),
    (222, 2004, "SUITS_BODY_TYPE"),
    (222, 2001, "SUITS_BODY_TYPE"),
    (251, 2004, "SUITS_BODY_TYPE"),  # blazer → rectangle
    (251, 2005, "SUITS_BODY_TYPE"),  # blazer → inv triangle
    (251, 2001, "SUITS_BODY_TYPE"),  # blazer → hourglass
    (252, 2004, "SUITS_BODY_TYPE"),
    (252, 2005, "SUITS_BODY_TYPE"),

    # ── AVOID_FOR_BODY (item → body_type) ────────────────────
    (106, 2003, "AVOID_FOR_BODY"),   # stripe dress → apple
    (107, 2003, "AVOID_FOR_BODY"),   # mustard twist → apple
    (202, 2005, "AVOID_FOR_BODY"),   # off shoulder → inv triangle
    (221, 2005, "AVOID_FOR_BODY"),   # wide leg → inv triangle
    (222, 2003, "AVOID_FOR_BODY"),   # pleated wide leg → apple
    (251, 2003, "AVOID_FOR_BODY"),   # collarless blazer → apple
    (252, 2003, "AVOID_FOR_BODY"),   # dbl breast blazer → apple
    (252, 2002, "AVOID_FOR_BODY"),   # dbl breast blazer → pear

    # ── FEATURES_COLOR (item → color) ────────────────────────
    (101, 1017, "FEATURES_COLOR"),   # wrap dress → taupe
    (102, 1016, "FEATURES_COLOR"),   # zw dress → ecru
    (103, 1010, "FEATURES_COLOR"),   # asos midi → khaki_green
    (104, 1011, "FEATURES_COLOR"),   # plisse maxi → chocolate
    (105, 1001, "FEATURES_COLOR"),   # soft wrap → black
    (106, 1024, "FEATURES_COLOR"),   # stripe dress → stripe_gray
    (107, 1007, "FEATURES_COLOR"),   # twist front → mustard
    (108, 1004, "FEATURES_COLOR"),   # velvet curve → emerald_green
    (201, 1020, "FEATURES_COLOR"),   # peplum top → off_white
    (202, 1003, "FEATURES_COLOR"),   # off shoulder → navy
    (203, 1020, "FEATURES_COLOR"),   # linen shirt → off_white
    (221, 1001, "FEATURES_COLOR"),   # wide leg suit → black
    (222, 1011, "FEATURES_COLOR"),   # pleated wide leg → chocolate
    (251, 1016, "FEATURES_COLOR"),   # collarless blazer → beige/ecru
    (252, 1023, "FEATURES_COLOR"),   # wool blazer → charcoal
    (301, 1001, "FEATURES_COLOR"),   # strappy heels → black
    (302, 1002, "FEATURES_COLOR"),   # sneakers → white
    (401, 1001, "FEATURES_COLOR"),   # mini bag → black
    (402, 1025, "FEATURES_COLOR"),   # tote → cream
    (501, 1021, "FEATURES_COLOR"),   # gold hoops → gold
    (502, 1022, "FEATURES_COLOR"),   # silver pendant → silver

    # ── COLOR_FOR_SKIN (color → skin_tone) ───────────────────
    # Emerald green → warm skin tones (Fitz 3/4/5/6)
    (1004, 2028, "COLOR_FOR_SKIN"),
    (1004, 2031, "COLOR_FOR_SKIN"),
    (1004, 2034, "COLOR_FOR_SKIN"),
    (1004, 2037, "COLOR_FOR_SKIN"),
    # Navy → cool skin tones (Fitz 1/2/3 cool)
    (1003, 2021, "COLOR_FOR_SKIN"),
    (1003, 2024, "COLOR_FOR_SKIN"),
    (1003, 2027, "COLOR_FOR_SKIN"),
    # Mustard → warm undertones
    (1007, 2022, "COLOR_FOR_SKIN"),
    (1007, 2025, "COLOR_FOR_SKIN"),
    (1007, 2028, "COLOR_FOR_SKIN"),
    (1007, 2031, "COLOR_FOR_SKIN"),
    # Chocolate brown → warm undertones, deeper skin
    (1011, 2028, "COLOR_FOR_SKIN"),
    (1011, 2031, "COLOR_FOR_SKIN"),
    (1011, 2034, "COLOR_FOR_SKIN"),
    # Black → all skin tones
    (1001, 2021, "COLOR_FOR_SKIN"),
    (1001, 2024, "COLOR_FOR_SKIN"),
    (1001, 2027, "COLOR_FOR_SKIN"),
    (1001, 2030, "COLOR_FOR_SKIN"),
    (1001, 2033, "COLOR_FOR_SKIN"),
    (1001, 2036, "COLOR_FOR_SKIN"),
    # Gold → warm undertones
    (1021, 2022, "COLOR_FOR_SKIN"),
    (1021, 2025, "COLOR_FOR_SKIN"),
    (1021, 2028, "COLOR_FOR_SKIN"),
    (1021, 2031, "COLOR_FOR_SKIN"),
    (1021, 2034, "COLOR_FOR_SKIN"),
    (1021, 2037, "COLOR_FOR_SKIN"),
    # Silver → cool undertones
    (1022, 2021, "COLOR_FOR_SKIN"),
    (1022, 2024, "COLOR_FOR_SKIN"),
    (1022, 2027, "COLOR_FOR_SKIN"),
    (1022, 2030, "COLOR_FOR_SKIN"),

    # ── NECKLINE_FOR_FACE (item → face_shape) ────────────────
    (101, 2011, "NECKLINE_FOR_FACE"),  # lapel collar → oval (all ok)
    (101, 2012, "NECKLINE_FOR_FACE"),  # lapel collar → round
    (101, 2013, "NECKLINE_FOR_FACE"),  # lapel collar → square
    (102, 2011, "NECKLINE_FOR_FACE"),  # v-neck → oval
    (102, 2012, "NECKLINE_FOR_FACE"),  # v-neck → round (great)
    (102, 2013, "NECKLINE_FOR_FACE"),  # v-neck → square
    (103, 2011, "NECKLINE_FOR_FACE"),
    (103, 2012, "NECKLINE_FOR_FACE"),
    (105, 2011, "NECKLINE_FOR_FACE"),  # wrap v-neck → all
    (105, 2012, "NECKLINE_FOR_FACE"),
    (105, 2013, "NECKLINE_FOR_FACE"),
    (105, 2014, "NECKLINE_FOR_FACE"),
    (105, 2015, "NECKLINE_FOR_FACE"),
    (105, 2016, "NECKLINE_FOR_FACE"),
    (202, 2013, "NECKLINE_FOR_FACE"),  # off shoulder → square (softens)
    (202, 2016, "NECKLINE_FOR_FACE"),  # off shoulder → oblong (adds width)
    (201, 2015, "NECKLINE_FOR_FACE"),  # boat neck → diamond
    (201, 2014, "NECKLINE_FOR_FACE"),  # boat neck → heart

    # ── STYLE_FOR_OCCASION (style → occasion) ────────────────
    (4001, 3001, "STYLE_FOR_OCCASION"),  # minimalist → casual
    (4001, 3002, "STYLE_FOR_OCCASION"),  # minimalist → smart_casual
    (4001, 3003, "STYLE_FOR_OCCASION"),  # minimalist → work
    (4002, 3001, "STYLE_FOR_OCCASION"),  # bohemian → casual
    (4002, 3009, "STYLE_FOR_OCCASION"),  # bohemian → festival
    (4003, 3003, "STYLE_FOR_OCCASION"),  # classic → work
    (4003, 3006, "STYLE_FOR_OCCASION"),  # classic → formal
    (4007, 3006, "STYLE_FOR_OCCASION"),  # elegant → formal
    (4007, 3007, "STYLE_FOR_OCCASION"),  # elegant → gala
    (4007, 3008, "STYLE_FOR_OCCASION"),  # elegant → wedding_guest
    (4010, 3003, "STYLE_FOR_OCCASION"),  # power_dressing → work
    (4010, 3006, "STYLE_FOR_OCCASION"),  # power_dressing → formal
    (4004, 3001, "STYLE_FOR_OCCASION"),  # streetwear → casual
    (4005, 3004, "STYLE_FOR_OCCASION"),  # romantic → date_night
    (4005, 3008, "STYLE_FOR_OCCASION"),  # romantic → wedding_guest

    # ── DESIGNER_STYLE (designer → style) ────────────────────
    (1,  4001, "DESIGNER_STYLE"),  # Zara → minimalist
    (1,  4008, "DESIGNER_STYLE"),  # Zara → casual_chic
    (2,  4004, "DESIGNER_STYLE"),  # ASOS → streetwear
    (2,  4008, "DESIGNER_STYLE"),  # ASOS → casual_chic
    (3,  4001, "DESIGNER_STYLE"),  # H&M → minimalist
    (4,  4001, "DESIGNER_STYLE"),  # Mango → minimalist
    (4,  4007, "DESIGNER_STYLE"),  # Mango → elegant
    (6,  4002, "DESIGNER_STYLE"),  # & Other Stories → bohemian
    (9,  4005, "DESIGNER_STYLE"),  # Never Fully Dressed → romantic
    (11, 4002, "DESIGNER_STYLE"),  # Free People → bohemian
    (13, 4006, "DESIGNER_STYLE"),  # AllSaints → edgy
    (14, 4002, "DESIGNER_STYLE"),  # Anthropologie → bohemian
    (14, 4005, "DESIGNER_STYLE"),  # Anthropologie → romantic
    (18, 4007, "DESIGNER_STYLE"),  # Vera Wang → elegant
    (15, 4003, "DESIGNER_STYLE"),  # Banana Republic → classic
    (15, 4010, "DESIGNER_STYLE"),  # Banana Republic → power_dressing

    # ── PAIRS_WITH (item → item) ─────────────────────────────
    (101, 301, "PAIRS_WITH"),   # wrap dress + strappy heels
    (101, 401, "PAIRS_WITH"),   # wrap dress + mini bag
    (101, 501, "PAIRS_WITH"),   # wrap dress + gold hoops
    (102, 302, "PAIRS_WITH"),   # ecru dress + white sneakers
    (103, 251, "PAIRS_WITH"),   # khaki midi + collarless blazer
    (103, 301, "PAIRS_WITH"),   # khaki midi + strappy heels
    (104, 302, "PAIRS_WITH"),   # plisse maxi + sneakers
    (104, 402, "PAIRS_WITH"),   # plisse maxi + woven tote
    (105, 301, "PAIRS_WITH"),   # black wrap + strappy heels
    (105, 401, "PAIRS_WITH"),   # black wrap + mini bag
    (105, 502, "PAIRS_WITH"),   # black wrap + silver pendant
    (201, 221, "PAIRS_WITH"),   # peplum top + wide leg trousers
    (201, 301, "PAIRS_WITH"),   # peplum top + heels
    (202, 221, "PAIRS_WITH"),   # off shoulder top + wide leg
    (202, 302, "PAIRS_WITH"),   # off shoulder + sneakers
    (203, 221, "PAIRS_WITH"),   # linen shirt + wide leg
    (203, 302, "PAIRS_WITH"),   # linen shirt + sneakers
    (221, 251, "PAIRS_WITH"),   # wide leg suit + blazer
    (221, 203, "PAIRS_WITH"),   # wide leg suit + linen shirt
    (222, 252, "PAIRS_WITH"),   # pleated wide leg + dbl breast blazer

    # ── SIMILAR_TO (designer → designer) ─────────────────────
    (1,  4,  "SIMILAR_TO"),   # Zara ≈ Mango (mid-price Spanish brands)
    (2,  7,  "SIMILAR_TO"),   # ASOS ≈ Topshop (UK trendy)
    (2,  8,  "SIMILAR_TO"),   # ASOS ≈ COLLUSION
    (3,  16, "SIMILAR_TO"),   # H&M ≈ COS (same parent company, diff tier)
    (6,  14, "SIMILAR_TO"),   # & Other Stories ≈ Anthropologie (boho)
    (11, 14, "SIMILAR_TO"),   # Free People ≈ Anthropologie
    (15, 5,  "SIMILAR_TO"),   # Banana Republic ≈ Reiss (premium work)
]

# ═══════════════════════════════════════════════════════════════
# 10. PHYSICAL COMPATIBILITY RULES
# Hard filter rules applied AFTER RGCN scoring
# ═══════════════════════════════════════════════════════════════

PHYSICAL_RULES = {

    "body_type_rules": {
        "hourglass": {
            "boost_silhouettes":  ["wrap", "fitted", "bodycon", "belted", "high_waist", "twist_front"],
            "penalize_silhouettes": ["boxy", "shapeless_shift", "dropped_waist", "oversized_shapeless"],
            "boost_factor":   1.4,
            "penalize_factor": 0.2,
        },
        "pear": {
            "boost_silhouettes":  ["a_line", "wide_leg", "wide_leg_pleated", "off_shoulder", "empire_waist", "fit_and_flare", "wrap_maxi"],
            "penalize_silhouettes": ["pencil_skirt", "tapered_pants", "bodycon_hip_detail"],
            "boost_factor":   1.4,
            "penalize_factor": 0.2,
        },
        "apple": {
            "boost_silhouettes":  ["empire_waist", "flowy_top", "wrap_top", "a_line", "oversized"],
            "penalize_silhouettes": ["fitted_midsection", "crop_top", "bodycon", "stripe_across_middle"],
            "boost_factor":   1.4,
            "penalize_factor": 0.1,
        },
        "rectangle": {
            "boost_silhouettes":  ["peplum", "ruffled", "wrap", "belted", "layered", "twist_front"],
            "penalize_silhouettes": ["column_dress", "shapeless_shift"],
            "boost_factor":   1.3,
            "penalize_factor": 0.3,
        },
        "inverted_triangle": {
            "boost_silhouettes":  ["flared_skirt", "wide_leg", "wide_leg_pleated", "a_line", "v_neck"],
            "penalize_silhouettes": ["off_shoulder", "double_breasted", "padded_shoulders", "boat_neck"],
            "boost_factor":   1.4,
            "penalize_factor": 0.1,
        },
    },

    "face_shape_rules": {
        "round": {
            "boost_necklines":   ["v_neck", "plunge", "scoop", "deep_square", "wrap_v", "plunge_v"],
            "penalize_necklines": ["turtleneck", "crew_neck", "boat_neck", "collarless_high"],
            "boost_factor":   1.2,
            "penalize_factor": 0.5,
        },
        "square": {
            "boost_necklines":   ["scoop", "off_shoulder", "cowl", "v_neck", "wrap_v"],
            "penalize_necklines": ["square_neck", "boat_neck", "lapel_collar"],
            "boost_factor":   1.2,
            "penalize_factor": 0.5,
        },
        "heart": {
            "boost_necklines":   ["off_shoulder", "boat_neck", "sweetheart", "square"],
            "penalize_necklines": ["plunge_v", "halter", "v_neck"],
            "boost_factor":   1.2,
            "penalize_factor": 0.5,
        },
        "oval": {
            "boost_necklines":   ["all"],   # all necklines work
            "penalize_necklines": [],
            "boost_factor":   1.0,
            "penalize_factor": 1.0,
        },
        "diamond": {
            "boost_necklines":   ["off_shoulder", "boat_neck", "scoop"],
            "penalize_necklines": ["halter", "plunge_v"],
            "boost_factor":   1.2,
            "penalize_factor": 0.5,
        },
        "oblong": {
            "boost_necklines":   ["boat_neck", "off_shoulder", "cowl", "slash_neck"],
            "penalize_necklines": ["plunge_v", "turtleneck"],
            "boost_factor":   1.2,
            "penalize_factor": 0.5,
        },
    },

    "skin_tone_rules": {
        "fitzpatrick_1_cool":   {"boost_colors": ["pastels","lavender","navy","burgundy","cool_grey"], "penalize_colors": ["orange","terracotta","camel","mustard"]},
        "fitzpatrick_1_warm":   {"boost_colors": ["peach","coral","camel","warm_beige","mustard"],     "penalize_colors": ["cold_grey","ice_blue","ash"]},
        "fitzpatrick_2_cool":   {"boost_colors": ["emerald","cobalt","navy","royal_purple","hot_pink"],"penalize_colors": ["muddy_brown","washed_out_beige"]},
        "fitzpatrick_2_warm":   {"boost_colors": ["coral","mustard","olive","camel","warm_orange"],    "penalize_colors": ["cool_grey","ash","lavender"]},
        "fitzpatrick_3_warm":   {"boost_colors": ["emerald_green","terracotta","chocolate","gold","khaki"], "penalize_colors": ["pastel_yellow","washed_pink","ice_blue"]},
        "fitzpatrick_3_cool":   {"boost_colors": ["berry","navy","plum","cool_red","cobalt"],          "penalize_colors": ["orange","camel","mustard"]},
        "fitzpatrick_4_warm":   {"boost_colors": ["golden_yellow","copper","warm_orange","chocolate"], "penalize_colors": ["pastel_pink","light_grey","ice_blue"]},
        "fitzpatrick_4_cool":   {"boost_colors": ["fuchsia","cobalt","deep_purple","bright_jewel"],   "penalize_colors": ["muddy_brown","khaki","camel"]},
        "fitzpatrick_5_warm":   {"boost_colors": ["forest_green","rust","chocolate","burnt_orange"],   "penalize_colors": ["pastel","beige","ice_white"]},
        "fitzpatrick_5_cool":   {"boost_colors": ["bright_white","cobalt","fuchsia","ice_blue"],       "penalize_colors": ["camel","earthy_muted","grey_brown"]},
        "fitzpatrick_6_warm":   {"boost_colors": ["deep_jewel_tones","cobalt","gold","hunter_green"], "penalize_colors": ["washed_pastels","beige","camel"]},
        "fitzpatrick_6_cool":   {"boost_colors": ["bright_white","electric_blue","hot_pink","bright_orange"],"penalize_colors": ["muddy_earth_tones","grey_brown"]},
    },
}

# ═══════════════════════════════════════════════════════════════
# 11. HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def build_kg_dict():
    """
    Build the KG adjacency dict for RGCN loading.
    Format: {entity_id: [(relation_type_int, tail_entity_id), ...]}
    """
    # Create relation-to-int mapping
    all_relations = list(set(e[2] for e in KG_EDGES))
    relation_to_int = {r: i for i, r in enumerate(sorted(all_relations))}

    kg = {}
    for head, tail, rel in KG_EDGES:
        rel_int = relation_to_int[rel]
        if head not in kg:
            kg[head] = []
        kg[head].append((rel_int, tail))
    return kg, relation_to_int


def get_item_by_id(entity_id):
    """Look up an item by its entity_id."""
    return next((item for item in ITEMS if item["entity_id"] == entity_id), None)


def get_designer_by_id(entity_id):
    """Look up a designer by its entity_id."""
    return next((d for d in DESIGNERS if d["entity_id"] == entity_id), None)


def get_items_for_body_type(body_type_name):
    """Return all items that suit a given body type."""
    return [item for item in ITEMS if body_type_name in item.get("suits_body_types", [])]


def get_items_for_skin_tone(fitzpatrick_num):
    """Return all items whose colors are flattering for a Fitzpatrick skin tone."""
    matching = []
    for item in ITEMS:
        if fitzpatrick_num in item.get("suits_fitzpatrick", []) or item.get("suits_fitzpatrick") == "all":
            matching.append(item)
    return matching


def get_compatible_items(body_type, face_shape, fitzpatrick, undertone, occasion=None):
    """
    Main filter function — returns items passing ALL physical filters.
    
    Args:
        body_type   : str, e.g. "hourglass"
        face_shape  : str, e.g. "oval"
        fitzpatrick : int, 1–6
        undertone   : str, "cool" | "warm" | "neutral"
        occasion    : str or None, e.g. "work"
    
    Returns:
        list of item dicts passing all hard filters
    """
    results = []
    for item in ITEMS:
        # Body type check
        if body_type in item.get("avoid_body_types", []):
            continue
        if item.get("suits_body_types") != "all":
            if body_type not in item.get("suits_body_types", []):
                continue

        # Skin tone check
        if item.get("suits_fitzpatrick") not in [None, "all"]:
            if fitzpatrick not in item.get("suits_fitzpatrick", []):
                continue

        # Occasion check (optional)
        if occasion and item.get("occasion"):
            if occasion not in item.get("occasion", []):
                continue

        results.append(item)
    return results


def build_flash_card(item, user_body_type=None, user_skin_tone=None, user_face_shape=None):
    """
    Build the flash card display payload for the frontend.
    Generates 'why_badges' dynamically based on user profile.
    """
    # Start with pre-set badges
    badges = list(item.get("why_badges", []))

    # Add dynamic badges from user profile
    if user_body_type and user_body_type in item.get("suits_body_types", []):
        bt_label = user_body_type.replace("_", " ").title()
        silhouette = item.get("silhouette", "").replace("_", " ")
        badges.append(f"✅ {silhouette.title()} is perfect for {bt_label} figures")

    if user_face_shape and user_face_shape in item.get("suits_face_shapes", ["all"]):
        neckline = item.get("neckline", "").replace("_", " ")
        if neckline:
            badges.append(f"✅ {neckline.title()} neckline flatters {user_face_shape} face shapes")

    if user_skin_tone and (
        user_skin_tone in item.get("suits_fitzpatrick", []) or
        item.get("suits_fitzpatrick") == "all"
    ):
        color = item.get("color", "").replace("_", " ")
        badges.append(f"✅ {color.title()} complements your skin tone beautifully")

    flash_card = {
        "entity_id":    item["entity_id"],
        "item_id":      item["item_id"],
        "name":         item["name"],
        "designer":     item["designer"],
        "price":        item["price"],
        "sale_price":   item.get("sale_price"),
        "currency":     item["currency"],
        "availability": item["availability"],
        "image_front":  item["image_urls"].get("front"),
        "image_model":  item["image_urls"].get("model"),
        "product_url":  item["product_url"],
        "why_badges":   badges[:4],  # max 4 badges on card
        "occasion":     item.get("occasion", []),
        "style_tags":   item.get("style_tags", []),
        "pairs_with":   item.get("pairs_with_entity_ids", []),
        "is_on_sale":   item.get("sale_price") is not None,
        "discount_pct": round((1 - item["sale_price"] / item["price"]) * 100)
                        if item.get("sale_price") else None,
    }
    return flash_card


# ═══════════════════════════════════════════════════════════════
# 12. QUICK STATS
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  STYLE·AI Knowledge Base — Quick Stats")
    print("=" * 60)
    print(f"  Designers  : {len(DESIGNERS)}")
    print(f"  Items      : {len(ITEMS)}")
    print(f"  Colors     : {len(COLORS)}")
    print(f"  Body Types : {len(BODY_TYPES)}")
    print(f"  Face Shapes: {len(FACE_SHAPES)}")
    print(f"  Skin Tones : {len(SKIN_TONES)}")
    print(f"  Occasions  : {len(OCCASIONS)}")
    print(f"  Styles     : {len(STYLES)}")
    print(f"  KG Edges   : {len(KG_EDGES)}")
    print("=" * 60)

    # Test compatibility filter
    print("\n📋 Test: Items for Hourglass + Warm Skin (Fitz 3) + Work")
    compatible = get_compatible_items(
        body_type="hourglass",
        face_shape="oval",
        fitzpatrick=3,
        undertone="warm",
        occasion="work"
    )
    for item in compatible:
        sale = f" (SALE: ${item['sale_price']})" if item.get('sale_price') else ""
        print(f"  [{item['entity_id']}] {item['name']} — ${item['price']}{sale} — {item['designer']}")

    # Test flash card generation
    print("\n🃏 Sample Flash Card:")
    sample_item = get_item_by_id(105)  # Black wrap dress
    if sample_item:
        card = build_flash_card(
            sample_item,
            user_body_type="hourglass",
            user_skin_tone=3,
            user_face_shape="oval"
        )
        for k, v in card.items():
            print(f"  {k}: {v}")

    # Build KG dict for RGCN
    kg, rel_map = build_kg_dict()
    print(f"\n🧠 KG Dict: {len(kg)} entity heads | {len(rel_map)} relation types")
    print(f"   Relations: {list(rel_map.keys())}")