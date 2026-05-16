"""
database.py
-----------
MongoDB integration for Big Mart AI Chatbot.
Handles chat sessions, messages, predictions, and uploaded dataset metadata.
"""

import os
import logging
from datetime import datetime, timezone
from typing import Optional, Any

from bson import ObjectId
from pymongo import MongoClient, DESCENDING
from pymongo.collection import Collection
from pymongo.database import Database

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────
# Connection
# ──────────────────────────────────────────────────────────

MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGODB_DB", "bigmart_chatbot")

_client: Optional[MongoClient] = None
_db: Optional[Database] = None


def get_db() -> Database:
    """Return (and lazily create) the global MongoDB database instance."""
    global _client, _db
    if _client is None:
        try:
            _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
            _client.admin.command("ping")          # quick connectivity check
            _db = _client[DB_NAME]
            _ensure_indexes(_db)
            logger.info("✅ MongoDB connected: %s / %s", MONGO_URI, DB_NAME)
        except Exception as exc:
            logger.error("❌ MongoDB connection failed: %s", exc)
            # Fallback to an in-memory mock so the app still works
            _client = None
            _db = _MockDatabase()
    return _db


def _ensure_indexes(db: Database):
    """Create indexes for efficient querying."""
    try:
        db.chat_sessions.create_index([("created_at", DESCENDING)])
        db.chat_sessions.create_index([("session_id", 1)], unique=True)
        db.messages.create_index([("session_id", 1), ("timestamp", DESCENDING)])
        db.predictions.create_index([("session_id", 1), ("timestamp", DESCENDING)])
    except Exception as exc:
        logger.warning("Index creation warning: %s", exc)


# ──────────────────────────────────────────────────────────
# In-memory fallback (no MongoDB)
# ──────────────────────────────────────────────────────────

class _MockCollection:
    """Simple in-memory dict-backed collection for offline use."""

    def __init__(self):
        self._store: list[dict] = []

    def insert_one(self, doc: dict):
        doc["_id"] = str(ObjectId())
        self._store.append(doc)

        class _Result:
            inserted_id = doc["_id"]
        return _Result()

    def find(self, query: dict = None, **kwargs) -> list:
        # Very naive filtering — good enough for demo fallback
        results = self._store[:]
        if query:
            for key, val in query.items():
                results = [r for r in results if r.get(key) == val]
        return results

    def find_one(self, query: dict = None):
        results = self.find(query)
        return results[0] if results else None

    def update_one(self, query: dict, update: dict, upsert: bool = False):
        pass

    def delete_one(self, query: dict):
        pass

    def count_documents(self, query: dict = None) -> int:
        return len(self.find(query))

    def create_index(self, *args, **kwargs):
        pass


class _MockDatabase:
    """In-memory DB for when MongoDB is unavailable."""

    def __init__(self):
        self._cols: dict[str, _MockCollection] = {}

    def __getitem__(self, name: str) -> _MockCollection:
        if name not in self._cols:
            self._cols[name] = _MockCollection()
        return self._cols[name]

    def __getattr__(self, name: str) -> _MockCollection:
        return self[name]


# ──────────────────────────────────────────────────────────
# Helper: serialise MongoDB docs
# ──────────────────────────────────────────────────────────

def _serialise(doc: dict) -> dict:
    """Convert ObjectId fields to strings for JSON compatibility."""
    if doc is None:
        return {}
    result = {}
    for k, v in doc.items():
        if isinstance(v, ObjectId):
            result[k] = str(v)
        elif isinstance(v, datetime):
            result[k] = v.isoformat()
        elif isinstance(v, dict):
            result[k] = _serialise(v)
        elif isinstance(v, list):
            result[k] = [_serialise(i) if isinstance(i, dict) else i for i in v]
        else:
            result[k] = v
    return result


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ──────────────────────────────────────────────────────────
# Chat Sessions
# ──────────────────────────────────────────────────────────

def create_session(title: str = "New Chat") -> dict:
    """Create a new chat session and return its document."""
    db = get_db()
    doc = {
        "session_id": str(ObjectId()),
        "title": title,
        "created_at": _now(),
        "updated_at": _now(),
        "message_count": 0,
    }
    result = db.chat_sessions.insert_one(doc)
    doc["_id"] = str(result.inserted_id)
    return _serialise(doc)


def list_sessions(limit: int = 50) -> list[dict]:
    """Return all chat sessions ordered by most recent."""
    db = get_db()
    try:
        cursor = db.chat_sessions.find({}).sort("created_at", DESCENDING).limit(limit)
        return [_serialise(s) for s in cursor]
    except Exception:
        results = db.chat_sessions.find({})
        return [_serialise(s) for s in results]


def get_session(session_id: str) -> Optional[dict]:
    db = get_db()
    doc = db.chat_sessions.find_one({"session_id": session_id})
    return _serialise(doc) if doc else None


def delete_session(session_id: str) -> bool:
    db = get_db()
    db.chat_sessions.delete_one({"session_id": session_id})
    db.messages.delete_one({"session_id": session_id})
    return True


def rename_session(session_id: str, new_title: str) -> bool:
    db = get_db()
    db.chat_sessions.update_one(
        {"session_id": session_id},
        {"$set": {"title": new_title, "updated_at": _now()}},
    )
    return True


# ──────────────────────────────────────────────────────────
# Messages
# ──────────────────────────────────────────────────────────

def save_message(session_id: str, role: str, content: str, metadata: dict = None) -> dict:
    """
    Save a single chat message.

    Args:
        session_id: Parent session ID.
        role: "user" | "assistant" | "system"
        content: Message text.
        metadata: Optional extra data (prediction result, charts, etc.)
    """
    db = get_db()
    doc = {
        "session_id": session_id,
        "role": role,
        "content": content,
        "metadata": metadata or {},
        "timestamp": _now(),
    }
    result = db.messages.insert_one(doc)
    doc["_id"] = str(result.inserted_id)

    # Bump session message count + updated_at
    try:
        db.chat_sessions.update_one(
            {"session_id": session_id},
            {"$inc": {"message_count": 1}, "$set": {"updated_at": _now()}},
        )
    except Exception:
        pass

    return _serialise(doc)


def get_messages(session_id: str, limit: int = 100) -> list[dict]:
    """Retrieve messages for a session in chronological order."""
    db = get_db()
    try:
        cursor = db.messages.find({"session_id": session_id}).sort("timestamp", 1).limit(limit)
        return [_serialise(m) for m in cursor]
    except Exception:
        results = db.messages.find({"session_id": session_id})
        return [_serialise(m) for m in results]


# ──────────────────────────────────────────────────────────
# Predictions
# ──────────────────────────────────────────────────────────

def save_prediction(session_id: str, input_data: dict, result: dict) -> dict:
    """Persist a prediction record."""
    db = get_db()
    doc = {
        "session_id": session_id,
        "input": input_data,
        "result": result,
        "timestamp": _now(),
    }
    res = db.predictions.insert_one(doc)
    doc["_id"] = str(res.inserted_id)
    return _serialise(doc)


def get_predictions(session_id: str, limit: int = 20) -> list[dict]:
    db = get_db()
    try:
        cursor = db.predictions.find({"session_id": session_id}).sort("timestamp", DESCENDING).limit(limit)
        return [_serialise(p) for p in cursor]
    except Exception:
        return []


def get_all_predictions(limit: int = 100) -> list[dict]:
    db = get_db()
    try:
        cursor = db.predictions.find({}).sort("timestamp", DESCENDING).limit(limit)
        return [_serialise(p) for p in cursor]
    except Exception:
        return []


# ──────────────────────────────────────────────────────────
# Dataset metadata
# ──────────────────────────────────────────────────────────

def save_dataset_meta(session_id: str, filename: str, summary: dict) -> dict:
    """Record metadata about an uploaded CSV."""
    db = get_db()
    doc = {
        "session_id": session_id,
        "filename": filename,
        "summary": summary,
        "uploaded_at": _now(),
    }
    res = db.datasets.insert_one(doc)
    doc["_id"] = str(res.inserted_id)
    return _serialise(doc)


def get_datasets(session_id: str) -> list[dict]:
    db = get_db()
    try:
        cursor = db.datasets.find({"session_id": session_id}).sort("uploaded_at", DESCENDING)
        return [_serialise(d) for d in cursor]
    except Exception:
        return []


# ──────────────────────────────────────────────────────────
# Analytics helpers
# ──────────────────────────────────────────────────────────

def get_global_stats() -> dict:
    """High-level stats for the admin/dashboard view."""
    db = get_db()
    try:
        return {
            "total_sessions": db.chat_sessions.count_documents({}),
            "total_messages": db.messages.count_documents({}),
            "total_predictions": db.predictions.count_documents({}),
            "total_datasets": db.datasets.count_documents({}),
        }
    except Exception:
        return {"total_sessions": 0, "total_messages": 0, "total_predictions": 0, "total_datasets": 0}
