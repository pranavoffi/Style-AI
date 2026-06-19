"""
session_store.py
----------------
SQLite-based session persistence for FashionBot.

Stores:
- Physical profiles
- User preferences  
- Conversation history
- User state vectors
- Wishlist items

Database: data/fashionbot.db
"""

import sqlite3
import json
import logging
import os
from typing import Optional, List, Dict, Any
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database path
DB_DIR = Path("data")
DB_PATH = DB_DIR / "fashionbot.db"


def init_db():
    """Initialize the database and create tables if they don't exist."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    # Sessions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            stage INTEGER DEFAULT 1,
            physical_profile TEXT,
            user_preferences TEXT,
            conversation_history TEXT,
            user_state TEXT,
            wishlist TEXT
        )
    """)
    
    conn.commit()
    conn.close()
    logger.info(f"Session DB ready: {DB_PATH}")


def _get_connection():
    """Get a database connection."""
    return sqlite3.connect(str(DB_PATH))


def create_session(session_id: str) -> bool:
    """
    Create a new session.
    
    Parameters
    ----------
    session_id : str
        Unique session identifier
        
    Returns
    -------
    bool
        True if created successfully
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO sessions (session_id, stage)
            VALUES (?, 1)
        """, (session_id,))
        conn.commit()
        logger.info(f"Session created: {session_id}")
        return True
    except sqlite3.IntegrityError:
        # Session already exists
        return False
    finally:
        conn.close()


def save_physical_profile(session_id: str, profile: Dict[str, Any]) -> bool:
    """
    Save physical profile for a session.
    
    Parameters
    ----------
    session_id : str
        Session identifier
    profile : dict
        Physical profile data
        
    Returns
    -------
    bool
        True if saved successfully
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        profile_json = json.dumps(profile)
        cursor.execute("""
            UPDATE sessions 
            SET physical_profile = ?, stage = 2, updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
        """, (profile_json, session_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def save_preferences(session_id: str, preferences: Dict[str, Any]) -> bool:
    """
    Save user preferences for a session.
    
    Parameters
    ----------
    session_id : str
        Session identifier
    preferences : dict
        User preferences data
        
    Returns
    -------
    bool
        True if saved successfully
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        prefs_json = json.dumps(preferences)
        cursor.execute("""
            UPDATE sessions 
            SET user_preferences = ?, stage = 3, updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
        """, (prefs_json, session_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def save_conversation(session_id: str, history: List[Dict[str, Any]]) -> bool:
    """
    Save conversation history for a session.
    
    Parameters
    ----------
    session_id : str
        Session identifier
    history : list
        Conversation history
        
    Returns
    -------
    bool
        True if saved successfully
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        history_json = json.dumps(history)
        cursor.execute("""
            UPDATE sessions 
            SET conversation_history = ?, updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
        """, (history_json, session_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def save_user_state(session_id: str, state: Dict[str, Any]) -> bool:
    """
    Save user state vector for a session.
    
    Parameters
    ----------
    session_id : str
        Session identifier
    state : dict
        User state data
        
    Returns
    -------
    bool
        True if saved successfully
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        state_json = json.dumps(state)
        cursor.execute("""
            UPDATE sessions 
            SET user_state = ?, stage = 4, updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
        """, (state_json, session_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def save_wishlist(session_id: str, wishlist: List[Dict[str, Any]]) -> bool:
    """
    Save wishlist items for a session.
    
    Parameters
    ----------
    session_id : str
        Session identifier
    wishlist : list
        Wishlist items
        
    Returns
    -------
    bool
        True if saved successfully
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        wishlist_json = json.dumps(wishlist)
        cursor.execute("""
            UPDATE sessions 
            SET wishlist = ?, updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
        """, (wishlist_json, session_id))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def load_session(session_id: str) -> Optional[Dict[str, Any]]:
    """
    Load a session from the database.
    
    Parameters
    ----------
    session_id : str
        Session identifier
        
    Returns
    -------
    dict or None
        Session data if found
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT session_id, stage, physical_profile, user_preferences,
                   conversation_history, user_state, wishlist
            FROM sessions
            WHERE session_id = ?
        """, (session_id,))
        
        row = cursor.fetchone()
        if row is None:
            return None
        
        return {
            "session_id": row[0],
            "stage": row[1],
            "physical_profile": json.loads(row[2]) if row[2] else None,
            "user_preferences": json.loads(row[3]) if row[3] else None,
            "conversation_history": json.loads(row[4]) if row[4] else [],
            "user_state": json.loads(row[5]) if row[5] else None,
            "wishlist": json.loads(row[6]) if row[6] else [],
        }
    finally:
        conn.close()


def list_sessions() -> List[Dict[str, Any]]:
    """
    List all sessions.
    
    Returns
    -------
    list
        List of all sessions with basic info
    """
    conn = _get_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT session_id, created_at, updated_at, stage
            FROM sessions
            ORDER BY updated_at DESC
        """)
        
        rows = cursor.fetchall()
        return [
            {
                "session_id": row[0],
                "created_at": row[1],
                "updated_at": row[2],
                "stage": row[3],
            }
            for row in rows
        ]
    finally:
        conn.close()


# Initialize on import
init_db()
