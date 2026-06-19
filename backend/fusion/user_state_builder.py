"""
user_state_builder.py
---------------------
Stage 4 — User State Builder.

Creates a unified 512D UserState from five encoders:
- PhysicalEncoder: encodes PhysicalProfile
- BehavioralEncoder: encodes like/dislike/skip history
- WardrobeEncoder: encodes outfit from body analysis
- ContextEncoder: encodes occasion + time + season
- PreferenceEncoder: encodes UserPreference

MLP fusion: concat([128D × 5]) = 640D → Linear(640,512) → ReLU → Linear(512,512) → 512D

Dependencies:
    pip install torch

Usage:
    builder = UserStateBuilder()
    state = builder.build_state(physical_profile, user_preferences, session_id="abc")
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
import numpy as np

import torch
import torch.nn as nn

from backend.vlm.physical_profile import PhysicalProfile
from backend.llm.chat_engine import UserPreference

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class UserState:
    """512D user state vector."""
    tensor: List[float] = field(default_factory=list)  # 512D as list
    session_id: str = ""
    physical_encoding: List[float] = field(default_factory=list)  # 128D
    behavioral_encoding: List[float] = field(default_factory=list)  # 128D
    wardrobe_encoding: List[float] = field(default_factory=list)  # 128D
    context_encoding: List[float] = field(default_factory=list)  # 128D
    preference_encoding: List[float] = field(default_factory=list)  # 128D
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_tensor(self) -> torch.Tensor:
        """Convert to PyTorch tensor."""
        return torch.tensor(self.tensor, dtype=torch.float32)
    
    @classmethod
    def from_tensor(cls, tensor: torch.Tensor, session_id: str = "") -> "UserState":
        """Create from PyTorch tensor."""
        return cls(
            tensor=tensor.cpu().tolist(),
            session_id=session_id,
        )


# ─────────────────────────────────────────────
# Encoders
# ─────────────────────────────────────────────

class PhysicalEncoder(nn.Module):
    """Encodes PhysicalProfile to 128D vector."""
    
    FACE_SHAPES = ["oval", "round", "square", "heart", "oblong", "diamond", "triangle", "rectangle"]
    BODY_TYPES = ["hourglass", "pear", "apple", "rectangle", "inverted_triangle"]
    SKIN_TONES = ["fitzpatrick i", "fitzpatrick ii", "fitzpatrick iii", 
                  "fitzpatrick iv", "fitzpatrick v", "fitzpatrick vi"]
    
    def __init__(self):
        super().__init__()
        # Embedding tables for categorical features
        self.face_shape_embed = nn.Embedding(len(self.FACE_SHAPES) + 1, 32)
        self.body_type_embed = nn.Embedding(len(self.BODY_TYPES) + 1, 32)
        self.skin_tone_embed = nn.Embedding(len(self.SKIN_TONES) + 1, 32)
        
        # MLP for numerical/continuous features
        # Input: 9 features (3 waist + 3 height + 3 proportions)
        self.mlp = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        
        # Final projection to 128D
        self.projection = nn.Linear(128, 128)
    
    def forward(self, profile: PhysicalProfile) -> torch.Tensor:
        # Get device from model parameters
        device = next(self.parameters()).device
        
        # Encode face shape
        face_idx = self.FACE_SHAPES.index(profile.face_shape.lower()) + 1 \
                   if profile.face_shape.lower() in self.FACE_SHAPES else 0
        face_emb = self.face_shape_embed(torch.tensor([face_idx]).to(device))
        
        # Encode body type
        body_idx = self.BODY_TYPES.index(profile.body_type.lower()) + 1 \
                   if profile.body_type.lower() in self.BODY_TYPES else 0
        body_emb = self.body_type_embed(torch.tensor([body_idx]).to(device))
        
        # Encode skin tone
        skin_idx = self.SKIN_TONES.index(profile.skin_tone.lower()) + 1 \
                   if profile.skin_tone.lower() in self.SKIN_TONES else 0
        skin_emb = self.skin_tone_embed(torch.tensor([skin_idx]).to(device))
        
        # Additional features from fashion notes
        num_features = []
        # Waist definition
        if profile.waist_definition == "defined":
            num_features = [1.0, 0.0, 0.0]
        elif profile.waist_definition == "moderate":
            num_features = [0.0, 1.0, 0.0]
        else:
            num_features = [0.0, 0.0, 1.0]
        
        # Height
        if profile.height_estimate == "tall":
            num_features.extend([1.0, 0.0, 0.0])
        elif profile.height_estimate == "petite":
            num_features.extend([0.0, 1.0, 0.0])
        else:
            num_features.extend([0.0, 0.0, 1.0])
        
        # Proportions
        if profile.proportions == "long_legs":
            num_features.extend([1.0, 0.0, 0.0])
        elif profile.proportions == "short_legs":
            num_features.extend([0.0, 1.0, 0.0])
        else:
            num_features.extend([0.0, 0.0, 1.0])
        
        # MLP for numerical features
        num_tensor = torch.tensor([num_features], dtype=torch.float32).to(device)
        num_emb = self.mlp(num_tensor)
        
        # Concatenate all embeddings
        combined = torch.cat([face_emb, body_emb, skin_emb, num_emb], dim=1)
        
        # Project to 128D
        output = self.projection(combined)
        return torch.relu(output)


class BehavioralEncoder(nn.Module):
    """Encodes user behavior (likes/dislikes/skips) to 128D."""
    
    def __init__(self, history_size: int = 100):
        super().__init__()
        # Track up to 100 actions
        self.history_size = history_size
        
        # Embedding for action types
        self.action_embed = nn.Embedding(4, 32)  # like/dislike/skip/wishlist
        
        # LSTM to encode sequence
        self.lstm = nn.LSTM(32, 64, batch_first=True, num_layers=1)
        
        # Project to 128D
        self.projection = nn.Linear(64, 128)
    
    def forward(self, actions: List[str]) -> torch.Tensor:
        """Encode a list of actions."""
        # Get device from model parameters
        device = next(self.parameters()).device
        
        # Map actions to indices
        action_map = {"like": 1, "dislike": 2, "skip": 3, "wishlist": 4}
        
        # Convert to indices
        indices = [action_map.get(a.lower(), 0) for a in actions[-self.history_size:]]
        
        # Pad if needed
        while len(indices) < self.history_size:
            indices.insert(0, 0)
        
        # Create tensor
        action_tensor = torch.tensor([indices], dtype=torch.long).to(device)
        
        # Get embeddings
        embeddings = self.action_embed(action_tensor)
        
        # LSTM
        lstm_out, (h_n, _) = self.lstm(embeddings)
        
        # Use last hidden state
        hidden = h_n[-1]  # [1, 64]
        
        # Project to 128D
        output = self.projection(hidden)
        return torch.relu(output)


class WardrobeEncoder(nn.Module):
    """Encodes current outfit/wardrobe info to 128D."""
    
    OUTFIT_TYPES = ["casual", "formal", "ethnic", "western", "sports", "business"]
    
    def __init__(self):
        super().__init__()
        self.outfit_embed = nn.Embedding(len(self.OUTFIT_TYPES) + 1, 64)
        
        # MLP for additional features
        self.mlp = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )
        
        # Project to 128D
        self.projection = nn.Linear(128, 128)
    
    def forward(self, outfit_description: str) -> torch.Tensor:
        """Encode outfit description."""
        # Get device from model parameters
        device = next(self.parameters()).device
        
        # Simple keyword matching for outfit type
        outfit_lower = outfit_description.lower()
        outfit_idx = 0
        for i, outfit_type in enumerate(self.OUTFIT_TYPES):
            if outfit_type in outfit_lower:
                outfit_idx = i + 1
                break
        
        # Get embedding
        outfit_emb = self.outfit_embed(torch.tensor([outfit_idx]).to(device))
        
        # Generate some features based on description length
        num_features = [min(len(outfit_description) / 100.0, 1.0)]
        
        # Add features for clothing items mentioned
        items = ["shirt", "pants", "dress", "jeans", "kurta", "saree", "suit"]
        for item in items:
            num_features.append(1.0 if item in outfit_lower else 0.0)
        
        # Pad to 32
        while len(num_features) < 32:
            num_features.append(0.0)
        
        num_tensor = torch.tensor([num_features], dtype=torch.float32).to(device)
        num_emb = self.mlp(num_tensor)
        
        # Combine and project
        combined = torch.cat([outfit_emb, num_emb], dim=1)
        output = self.projection(combined)
        return torch.relu(output)


class ContextEncoder(nn.Module):
    """Encodes context (occasion, time, season) to 128D."""
    
    OCCASIONS = ["wedding", "casual", "office", "party", "festive", 
                "beach", "sport", "date", "college", "formal"]
    
    def __init__(self):
        super().__init__()
        self.occasion_embed = nn.Embedding(len(self.OCCASIONS) + 1, 64)
        
        # Time of day encoding
        self.time_embed = nn.Embedding(4, 32)  # morning/afternoon/evening/night
        
        # Season encoding
        self.season_embed = nn.Embedding(4, 32)  # spring/summer/autumn/winter
        
        # Project to 128D
        self.projection = nn.Linear(128, 128)
    
    def forward(self, occasion: str, time_of_day: str = "day", season: str = "summer") -> torch.Tensor:
        """Encode context."""
        # Get device from model parameters
        device = next(self.parameters()).device
        
        # Occasion
        occ_idx = self.OCCASIONS.index(occasion.lower()) + 1 \
                  if occasion.lower() in self.OCCASIONS else 0
        occ_emb = self.occasion_embed(torch.tensor([occ_idx]).to(device))
        
        # Time
        time_map = {"morning": 1, "afternoon": 2, "evening": 3, "night": 4}
        time_idx = time_map.get(time_of_day.lower(), 0)
        time_emb = self.time_embed(torch.tensor([time_idx]).to(device))
        
        # Season
        season_map = {"spring": 1, "summer": 2, "autumn": 3, "winter": 4}
        season_idx = season_map.get(season.lower(), 0)
        season_emb = self.season_embed(torch.tensor([season_idx]).to(device))
        
        # Combine and project
        combined = torch.cat([occ_emb, time_emb, season_emb], dim=1)
        output = self.projection(combined)
        return torch.relu(output)


class PreferenceEncoder(nn.Module):
    """Encodes UserPreference to 128D."""
    
    STYLES = ["casual", "formal", "ethnic", "western", "fusion"]
    BUDGETS = ["under_500", "500_2000", "2000_5000", "5000_plus"]
    BRANDS = ["Zara", "H&M", "Myntra", "Unbranded", "No preference"]
    
    def __init__(self):
        super().__init__()
        
        self.style_embed = nn.Embedding(len(self.STYLES) + 1, 32)
        self.budget_embed = nn.Embedding(len(self.BUDGETS) + 1, 32)
        self.brand_embed = nn.Embedding(len(self.BRANDS) + 1, 32)
        
        # Color encoder (bag of words)
        self.color_embed = nn.Embedding(50, 32)  # Up to 50 colors
        
        # MLP: 128D input -> 64D -> output
        self.mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        
        # Project to 128D - takes MLP output (64D) and projects to 128D
        self.projection = nn.Linear(64, 128)
    
    def forward(self, prefs: UserPreference) -> torch.Tensor:
        """Encode user preferences."""
        # Get device from model parameters
        device = next(self.parameters()).device
        
        # Style
        style_idx = self.STYLES.index(prefs.style.lower()) + 1 \
                    if prefs.style.lower() in self.STYLES else 0
        style_emb = self.style_embed(torch.tensor([style_idx]).to(device))
        
        # Budget
        budget_idx = self.BUDGETS.index(prefs.budget_range.lower()) + 1 \
                      if prefs.budget_range.lower() in self.BUDGETS else 0
        budget_emb = self.budget_embed(torch.tensor([budget_idx]).to(device))
        
        # Brand
        brand_idx = self.BRANDS.index(prefs.brand_preference) + 1 \
                    if prefs.brand_preference in self.BRANDS else 0
        brand_emb = self.brand_embed(torch.tensor([brand_idx]).to(device))
        
        # Colors (bag of words approach)
        color_indices = []
        known_colors = [
            "red", "blue", "green", "black", "white", "pink", "yellow",
            "orange", "purple", "brown", "beige", "grey", "navy", "maroon",
            "cream", "peach", "teal", "olive", "gold", "silver"
        ]
        for color in prefs.preferred_colors:
            color_lower = color.lower()
            if color_lower in known_colors:
                color_indices.append(known_colors.index(color_lower) + 1)
        
        # Pad to 20
        while len(color_indices) < 20:
            color_indices.append(0)
        
        color_tensor = torch.tensor([color_indices[:20]], dtype=torch.long).to(device)
        color_emb = self.color_embed(color_tensor).mean(dim=1)  # Average
        
        # Combine and project
        # style_emb (32) + budget_emb (32) + brand_emb (32) + color_emb (32) = 128
        combined = torch.cat([style_emb, budget_emb, brand_emb, color_emb], dim=1)
        mlp_out = self.mlp(combined)
        # mlp_out is 64D, project to 128D
        output = self.projection(mlp_out)
        return torch.relu(output)


# ─────────────────────────────────────────────
# MLP Fusion
# ─────────────────────────────────────────────

class FusionMLP(nn.Module):
    """MLP fusion of 5 × 128D = 640D → 512D."""
    
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(640, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ─────────────────────────────────────────────
# User State Builder
# ─────────────────────────────────────────────

class UserStateBuilder:
    """
    Builds 512D UserState from encoders.
    
    Usage:
        builder = UserStateBuilder()
        state = builder.build_state(
            physical_profile=profile,
            user_preferences=prefs,
            session_id="abc",
            behavioral_history=["like", "dislike"]
        )
    """
    
    EMBEDDING_DIM = 128
    STATE_DIM = 512
    
    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize encoders
        self.physical_encoder = PhysicalEncoder().to(self.device)
        self.behavioral_encoder = BehavioralEncoder().to(self.device)
        self.wardrobe_encoder = WardrobeEncoder().to(self.device)
        self.context_encoder = ContextEncoder().to(self.device)
        self.preference_encoder = PreferenceEncoder().to(self.device)
        
        # Initialize fusion MLP
        self.fusion_mlp = FusionMLP().to(self.device)
        
        logger.info(f"UserStateBuilder initialized on {self.device}")
    
    def eval(self):
        """Set all encoders to eval mode."""
        self.physical_encoder.eval()
        self.behavioral_encoder.eval()
        self.wardrobe_encoder.eval()
        self.context_encoder.eval()
        self.preference_encoder.eval()
        self.fusion_mlp.eval()
    
    def build_state(
        self,
        physical_profile: PhysicalProfile,
        user_preferences: Optional[UserPreference] = None,
        session_id: str = "",
        behavioral_history: Optional[List[str]] = None,
        outfit_description: str = "",
        time_of_day: str = "day",
        season: str = "summer",
    ) -> UserState:
        """
        Build user state from all inputs.
        
        Parameters
        ----------
        physical_profile : PhysicalProfile
            From Stage 2
        user_preferences : UserPreference, optional
            From Stage 3
        session_id : str
            Session identifier
        behavioral_history : List[str], optional
            List of actions: "like", "dislike", "skip", "wishlist"
        outfit_description : str
            Current outfit from body analysis
        time_of_day : str
            morning/afternoon/evening/night
        season : str
            spring/summer/autumn/winter
            
        Returns
        -------
        UserState
            512D state vector
        """
        
        self.eval()  # Ensure eval mode
        
        with torch.no_grad():
            # Encode physical profile (128D)
            physical_enc = self.physical_encoder(physical_profile)
            
            # Encode behavioral history (128D)
            history = behavioral_history if behavioral_history else []
            behavioral_enc = self.behavioral_encoder(history)
            
            # Encode wardrobe (128D)
            outfit = outfit_description if outfit_description else "casual"
            wardrobe_enc = self.wardrobe_encoder(outfit)
            
            # Encode context (128D)
            occasion = user_preferences.occasion if user_preferences else "casual"
            context_enc = self.context_encoder(occasion, time_of_day, season)
            
            # Encode preferences (128D)
            if user_preferences:
                preference_enc = self.preference_encoder(user_preferences)
            else:
                # Default preference encoding
                default_prefs = UserPreference(
                    occasion="casual",
                    style="casual",
                    budget_range="500_2000",
                    preferred_colors=["neutral"],
                    brand_preference="No preference",
                )
                preference_enc = self.preference_encoder(default_prefs)
            
            # Concatenate all encodings (640D)
            combined = torch.cat([
                physical_enc, 
                behavioral_enc, 
                wardrobe_enc, 
                context_enc, 
                preference_enc
            ], dim=1)
            
            # Apply MLP fusion
            state_tensor = self.fusion_mlp(combined)
            
            # Create UserState
            state = UserState(
                tensor=state_tensor.cpu().tolist()[0],
                session_id=session_id,
                physical_encoding=physical_enc.cpu().tolist()[0],
                behavioral_encoding=behavioral_enc.cpu().tolist()[0],
                wardrobe_encoding=wardrobe_enc.cpu().tolist()[0],
                context_encoding=context_enc.cpu().tolist()[0],
                preference_encoding=preference_enc.cpu().tolist()[0],
            )
        
        return state
    
    def update_state(
        self,
        current_state: UserState,
        action: str,
    ) -> UserState:
        """
        Update user state based on action.
        
        Parameters
        ----------
        current_state : UserState
            Current state
        action : str
            "like", "dislike", "skip", "wishlist"
            
        Returns
        -------
        UserState
            Updated state
        """
        
        # This would ideally use the behavioral encoder to update
        # For now, we just return the current state
        # In a full implementation, this would add the action to history
        # and re-encode
        
        logger.info(f"Action recorded: {action}")
        return current_state


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from backend.vlm.physical_profile import PhysicalProfile
    from backend.llm.chat_engine import UserPreference
    
    # Create mock inputs
    profile = PhysicalProfile(
        face_shape="oval",
        body_type="hourglass",
        skin_tone="Fitzpatrick III",
        undertone="warm",
        height_estimate="average",
        waist_definition="defined",
        proportions="balanced",
    )
    
    prefs = UserPreference(
        occasion="wedding",
        style="ethnic",
        budget_range="2000_5000",
        preferred_colors=["red", "gold"],
        brand_preference="Myntra",
    )
    
    # Build state
    builder = UserStateBuilder()
    state = builder.build_state(
        physical_profile=profile,
        user_preferences=prefs,
        session_id="test123",
        behavioral_history=["like"],
        outfit_description="casual shirt and jeans",
    )
    
    print(f"UserState built: {len(state.tensor)}D vector")
    print(f"Session ID: {state.session_id}")
