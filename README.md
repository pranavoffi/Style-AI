# StyleAI — AI Fashion & Hair Studio

StyleAI is an end-to-end AI-powered fashion assistant that combines computer vision, large language models, and a fashion knowledge graph to deliver personalized outfit and hairstyle recommendations. Users upload a single photo and receive tailored style suggestions, a conversational preference engine, flash card product recommendations, and a virtual try-on experience — all running from a unified Streamlit interface backed by a FastAPI REST/WebSocket API.

---

## Features

- **AI Costume Generator** — A 6-stage pipeline that analyzes your photo, chats to learn your preferences, and recommends real products matched to your body type, skin tone, and occasion.
- **Hairstyle Recommender** — Standalone face-shape analysis powered by LLaVA that recommends and generates personalized hairstyles via Replicate.
- **Virtual Try-On** — Uses Replicate's `flux-2-pro` image-to-image model to overlay selected outfits onto the user's photo.
- **Fashion Knowledge Graph** — A NetworkX + R-GCN graph encoding 50+ products across 7 relation types (body type, skin tone, occasion, color, brand, platform, pairing) for semantically rich scoring.
- **Conversational Preference Engine** — Llama 3.1 via Ollama handles multi-turn preference extraction (occasion, style, budget, colors, brands) with full streaming and offline rule-based fallback.
- **Flash Card UI** — Product cards with real CDN images, platform badges (Myntra, Flipkart, Amazon), KG match tags, match percentage, and Like/Wishlist/Details actions.
- **Session Persistence** — SQLite-backed session store with optional Redis caching for profiles, preferences, conversation history, and wishlists.
- **REST + WebSocket API** — FastAPI backend ready to plug into any Next.js or mobile frontend.

---

## Architecture

```
frontend/app.py  (Streamlit)
        │
        ▼
backend/api/main.py  (FastAPI — REST + WebSocket)
        │
        ├── Stage 1 │ cv/image_splitter.py        → YOLOv8 + OpenCV + MediaPipe
        ├── Stage 2 │ vlm/face_analyzer.py         → LLaVA 7B via Ollama
        │           │ vlm/body_analyzer.py          → LLaVA 7B via Ollama
        │           │ vlm/physical_profile.py       → merged PhysicalProfile
        ├── Stage 3 │ llm/chat_engine.py            → Llama 3.1 via Ollama (streaming)
        ├── Stage 4 │ fusion/user_state_builder.py  → 5-encoder MLP → 512D UserState
        ├── Stage 5 │ kg/fashion_kg.py              → NetworkX Knowledge Graph
        │           │ kg/rgcn.py / rgcn_model.py    → R-GCN scoring
        ├── Stage 6 │ recommender/flash_card.py     → Flash card renderer
        │           │ sd/tryon.py                   → Replicate virtual try-on
        │
        └── hairstyle/
                ├── vlm_client.py                  → LLaVA face shape analysis
                ├── recommender.py                 → Rule-based style ranking
                ├── replicate_generator.py         → Replicate image generation
                └── parser.py                      → VLM output parser
```

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed locally with the following models pulled:
  ```bash
  ollama pull llava:7b
  ollama pull llama3.1
  ollama pull gemma3
  ```
- A [Replicate](https://replicate.com) account with an API token (for virtual try-on and hairstyle image generation)
- *(Optional)* Redis for session caching

---

## Installation

```bash
git clone <repo-url>
cd STYLE_AI

# Install all dependencies
pip install -r requirements.txt

# Or install only the frontend dependencies
pip install -r frontend/requirements.txt
```

---

## Configuration

Create a `.env` file in the project root:

```env
REPLICATE_API_TOKEN=r8_your_token_here

# Optional: set to 1 to bypass Ollama for UI testing
MOCK_MODE=0

# Optional: Redis connection (falls back to in-memory if not set)
# REDIS_URL=redis://localhost:6379
```

---

## Running the App

### Streamlit frontend (all-in-one)

```bash
streamlit run frontend/app.py
```

The app opens at `http://localhost:8501`. From the landing page, choose between the **AI Costume Generator** and the **Hairstyle Recommender**.

### FastAPI backend (for API / Next.js integration)

```bash
uvicorn backend.api.main:app --reload --port 8000
```

Interactive API docs are available at `http://localhost:8000/api/docs`.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/session/start` | Create or resume a session |
| `POST` | `/api/upload` | Stage 1 + 2: image splitting and profile build |
| `WS` | `/api/chat/{session_id}` | Stage 3: real-time streaming conversation |
| `POST` | `/api/recommend` | Stage 4 + 5: fusion + KG graph scoring |
| `POST` | `/api/wishlist/add` | Save a liked product |
| `GET` | `/api/wishlist/{session_id}` | Retrieve wishlist |

---

## Project Structure

```
STYLE_AI/
├── backend/
│   ├── api/          # FastAPI app and route handlers
│   ├── cv/           # Image splitting (YOLOv8 + MediaPipe + OpenCV)
│   ├── db/           # SQLite session store
│   ├── fusion/       # 512D user state builder (5-encoder MLP)
│   ├── hairstyle/    # Hairstyle VLM client, rule engine, and Replicate generator
│   ├── kg/           # Fashion knowledge graph, crawler, R-GCN
│   ├── llm/          # Conversational chat engine (Llama 3.1)
│   ├── recommender/  # Flash card rendering and product recommendation
│   ├── sd/           # Virtual try-on via Replicate flux-2-pro
│   └── vlm/          # Face and body analyzers (LLaVA), physical profile builder
├── data/
│   └── fashionbot.db # SQLite database
├── frontend/
│   ├── app.py        # Unified Streamlit application
│   └── requirements.txt
├── requirements.txt
└── yolov8s-seg.pt    # YOLOv8 segmentation weights
```

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Frontend UI |
| `fastapi` + `uvicorn` | REST and WebSocket backend |
| `ollama` | Local LLM/VLM inference (LLaVA, Llama 3.1, Gemma 3) |
| `replicate` | Cloud image generation and virtual try-on |
| `ultralytics` | YOLOv8 segmentation for image splitting |
| `mediapipe` | Body pose estimation |
| `opencv-python-headless` | Face detection and image processing |
| `torch` + `torch-geometric` | R-GCN graph neural network |
| `networkx` | Fashion knowledge graph |
| `Pillow` | Image handling |
| `python-dotenv` | Environment variable management |

---

## Mock Mode

To test the UI without Ollama running locally, set `MOCK_MODE=1` in your environment. This bypasses all VLM and LLM calls and returns synthetic profile data so you can navigate the full pipeline.

```bash
MOCK_MODE=1 streamlit run frontend/app.py
```
