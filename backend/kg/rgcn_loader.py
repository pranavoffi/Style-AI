"""
rgcn_loader.py
──────────────
Bridge between the friend's trained RGCN model and FashionBot's
KGScorer. Loads pre-trained embeddings and provides cosine
similarity scoring between user vectors and items.
"""
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class FriendRGCNLoader:
    """
    Loads the pre-trained FashionRGCN embeddings and provides
    cosine similarity scoring between a user vector and all items.
    
    Used by KGScorer as a drop-in embedding source.
    The friend's model scored products by:
        1. Getting user embedding from entity2idx
        2. Getting item embeddings for all 40 items
        3. Computing cosine similarity between user and each item
        4. Returning top-K item entity_ids with scores
    
    Since FashionBot users are new (not in entity2idx),
    we use the ITEM embeddings directly to score against
    the 512D user_state from Stage 4.
    
    Integration approach:
        user_state (512D) → project to 256D → cosine sim with item embeddings
    """

    EMBEDDINGS_PATH = "data/models/fashion_embeddings.pt"
    MODEL_PATH      = "data/models/fashion_rgcn.pt"

    def __init__(self, device: str = "cuda"):
        self.device     = device if torch.cuda.is_available() else "cpu"
        self.embeddings = None   # [num_entities, 256] tensor
        self.entity2idx = {}     # entity_str → int index
        self.item_embs  = None   # [40, 256] item embeddings only
        self.item_keys  = []     # list of "entity_101", "entity_102" etc.
        self.item_eids = []     # list of int entity_ids e.g. [101,102,...]
        self._loaded    = False

        # Projection layer: 512D user_state → 256D RGCN space
        self.projector  = nn.Linear(512, 256, bias=False).to(self.device)
        nn.init.xavier_uniform_(self.projector.weight)

    def load(self) -> bool:
        """
        Load embeddings from fashion_embeddings.pt.
        Returns True if successful, False if file not found.
        """
        import os
        if not os.path.exists(self.EMBEDDINGS_PATH):
            logger.warning(
                f"[RGCNLoader] Embeddings not found at {self.EMBEDDINGS_PATH}. "
                "Copy fashion_embeddings.pt to data/models/ folder."
            )
            return False

        try:
            data = torch.load(self.EMBEDDINGS_PATH, map_location="cpu")
            self.embeddings = data["embeddings"]   # [N, 256]
            self.entity2idx = data["entity2idx"]   # {str → int}

            # Extract item embeddings only (entity_101 to entity_140)
            # Items have entity_ids 101-140 based on graph_dataset.py
            from backend.kg.graph_dataset import ITEMS
            self.item_keys = [f"entity_{item['entity_id']}" for item in ITEMS]
            self.item_eids = [item['entity_id'] for item in ITEMS]

            item_idxs = []
            valid_keys = []
            for key in self.item_keys:
                if key in self.entity2idx:
                    item_idxs.append(self.entity2idx[key])
                    valid_keys.append(key)

            self.item_keys = valid_keys
            self.item_embs = self.embeddings[item_idxs]  # [40, 256]

            # L2-normalize item embeddings for cosine similarity
            self.item_embs = F.normalize(self.item_embs, dim=1)

            self._loaded = True
            logger.info(
                f"[RGCNLoader] Loaded {len(self.item_keys)} item embeddings "
                f"from {self.embeddings.shape[0]} total entities"
            )
            return True

        except Exception as e:
            logger.error(f"[RGCNLoader] Failed to load embeddings: {e}")
            return False

    def score_items_for_user(
        self,
        user_state_vector,   # 512D tensor or list from Stage 4
        top_k: int = 40,
    ) -> list:
        """
        Score all 40 items against the user state vector.

        Returns list of dicts sorted by score descending:
        [
            {"entity_key": "entity_101", "score": 0.87},
            {"entity_key": "entity_102", "score": 0.72},
            ...
        ]
        """
        if not self._loaded:
            self.load()

        if self.item_embs is None:
            # Fallback — return equal scores so KGScorer context still works
            return [{"entity_key": k, "score": 0.5} for k in self.item_keys]

        try:
            # Convert user_state to tensor if needed
            if isinstance(user_state_vector, list):
                user_vec = torch.tensor(user_state_vector, dtype=torch.float32)
            elif hasattr(user_state_vector, 'detach'):
                user_vec = user_state_vector.detach().cpu().float()
            else:
                user_vec = torch.tensor(user_state_vector, dtype=torch.float32)

            # Flatten to 1D if needed
            user_vec = user_vec.flatten()

            # Project 512D → 256D to match RGCN embedding space
            with torch.no_grad():
                user_vec_256 = self.projector(
                    user_vec.to(self.device)
                ).cpu()

            # L2-normalize
            user_vec_256 = F.normalize(user_vec_256.unsqueeze(0), dim=1).squeeze(0)

            # Cosine similarity with all item embeddings
            scores = torch.matmul(self.item_embs, user_vec_256)  # [40]

            top_scores, top_indices = torch.topk(scores, min(top_k, len(self.item_keys)))

            return [
                {
                    "entity_key": self.item_keys[i],
                    "score": float(s),
                }
                for i, s in zip(top_indices.tolist(), top_scores.tolist())
            ]

        except Exception as e:
            logger.error(f"[RGCNLoader] Scoring error: {e}")
            return [{"entity_key": k, "score": 0.5} for k in self.item_keys]

    def score_items(self, user_state_vector) -> dict:
        """
        Score all items against user_state_vector.
        Returns dict {entity_id_int → float_score}
        e.g. {101: 0.87, 102: 0.71, ...}
        """
        if not self._loaded:
            ok = self.load()
            if not ok or self.item_embs is None:
                return {eid: 0.5 for eid in self.item_eids}

        try:
            import torch
            import torch.nn.functional as F

            # Normalise input to 1D float32 tensor
            if hasattr(user_state_vector, "user_vector"):
                vec = user_state_vector.user_vector
            else:
                vec = user_state_vector

            if isinstance(vec, list):
                vec = torch.tensor(vec, dtype=torch.float32)
            elif hasattr(vec, "detach"):
                vec = vec.detach().cpu().float()
            else:
                vec = torch.tensor(vec, dtype=torch.float32)

            vec = vec.flatten()

            # Project 512D → 256D
            with torch.no_grad():
                vec_256 = self.projector(vec)
                vec_256 = F.normalize(vec_256.unsqueeze(0), dim=1).squeeze(0)

            # Cosine similarity
            scores = torch.matmul(self.item_embs, vec_256)  # [N]

            return {
                eid: float(scores[i])
                for i, eid in enumerate(self.item_eids)
            }

        except Exception as e:
            logger.error(f"[RGCNLoader] score_items failed: {e}")
            return {eid: 0.5 for eid in self.item_eids}

    def get_item_embedding(self, entity_key: str):
        """Get the 256D embedding for a specific item."""
        if not self._loaded:
            self.load()
        if entity_key in self.entity2idx and self.embeddings is not None:
            idx = self.entity2idx[entity_key]
            return self.embeddings[idx]
        return None
