"""SQLite persistence for uploaded knowledge files and IP-scoped chat history."""

import hashlib
import hmac
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, Request

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).with_name("data")))
DATABASE_PATH = DATA_DIR / "chatbot.sqlite3"
UPLOAD_DIR = DATA_DIR / "uploads"
KNOWLEDGE_DIR = Path(__file__).with_name("knowledge")
GLOBAL_OWNER = "global"


@contextmanager
def connect():
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_store() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                owner_key TEXT NOT NULL,
                original_name TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                is_shared INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(owner_key, storage_path)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB,
                embedding_model TEXT,
                UNIQUE(document_id, chunk_index)
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                owner_key TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS conversations_owner_updated
                ON conversations(owner_key, updated_at DESC);
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS messages_conversation_id ON messages(conversation_id, id);
            """
        )


def client_owner_key(request: Request) -> str:
    address = request.client.host if request.client else "unknown"
    if os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true":
        forwarded_for = request.headers.get("x-forwarded-for", "")
        if forwarded_for.strip():
            address = forwarded_for.split(",", 1)[0].strip()
    secret = os.getenv("IP_HASH_SECRET")
    if not secret:
        key_path = DATA_DIR / ".ip_hash_secret"
        try:
            with key_path.open("xb") as key_file:
                key_file.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
        secret = key_path.read_bytes().hex()
    digest = hmac.new(secret.encode("utf-8"), address.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_conversation(owner_key: str) -> dict:
    now = utc_now()
    conversation = {"id": str(uuid.uuid4()), "title": "New chat", "created_at": now, "updated_at": now}
    with connect() as db:
        db.execute(
            "INSERT INTO conversations(id, owner_key, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conversation["id"], owner_key, conversation["title"], now, now),
        )
    return conversation


def require_conversation(owner_key: str, conversation_id: str | None) -> str:
    if not conversation_id:
        return create_conversation(owner_key)["id"]
    with connect() as db:
        found = db.execute(
            "SELECT id FROM conversations WHERE id = ? AND owner_key = ?",
            (conversation_id, owner_key),
        ).fetchone()
    if not found:
        raise HTTPException(status_code=404, detail="Chat not found for this client IP.")
    return conversation_id


def list_conversations(owner_key: str) -> list[dict]:
    with connect() as db:
        rows = db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE owner_key = ? ORDER BY updated_at DESC LIMIT 40",
            (owner_key,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_messages(owner_key: str, conversation_id: str) -> list[dict]:
    with connect() as db:
        exists = db.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND owner_key = ?",
            (conversation_id, owner_key),
        ).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Chat not found for this client IP.")
        rows = db.execute(
            "SELECT id, role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def recent_messages(owner_key: str, conversation_id: str, limit: int = 12) -> list[dict]:
    with connect() as db:
        rows = db.execute(
            "SELECT m.role, m.content FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE c.id = ? AND c.owner_key = ? ORDER BY m.id DESC LIMIT ?",
            (conversation_id, owner_key, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def save_message(owner_key: str, conversation_id: str, role: str, content: str) -> int:
    now = utc_now()
    with connect() as db:
        cursor = db.execute(
            "INSERT INTO messages(conversation_id, role, content, created_at) "
            "SELECT id, ?, ?, ? FROM conversations WHERE id = ? AND owner_key = ?",
            (role, content, now, conversation_id, owner_key),
        )
        if role == "user":
            title = " ".join(content.split())[:64] or "New chat"
            db.execute(
                "UPDATE conversations SET title = CASE WHEN title = 'New chat' THEN ? ELSE title END, updated_at = ? "
                "WHERE id = ? AND owner_key = ?",
                (title, now, conversation_id, owner_key),
            )
        else:
            db.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ? AND owner_key = ?",
                (now, conversation_id, owner_key),
            )
        return int(cursor.lastrowid)


def edit_user_message(owner_key: str, conversation_id: str, message_id: int, content: str) -> bool:
    """Replace a user message and remove later turns so the conversation stays consistent."""
    with connect() as db:
        target = db.execute(
            "SELECT m.id FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.id = ? AND m.conversation_id = ? AND m.role = 'user' AND c.owner_key = ?",
            (message_id, conversation_id, owner_key),
        ).fetchone()
        if target is None:
            return False
        now = utc_now()
        db.execute("UPDATE messages SET content = ? WHERE id = ?", (content, message_id))
        db.execute("DELETE FROM messages WHERE conversation_id = ? AND id > ?", (conversation_id, message_id))
        title = " ".join(content.split())[:64] or "New chat"
        db.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND owner_key = ?",
            (title, now, conversation_id, owner_key),
        )
    return True


def delete_conversation(owner_key: str, conversation_id: str) -> None:
    with connect() as db:
        cursor = db.execute(
            "DELETE FROM conversations WHERE id = ? AND owner_key = ?",
            (conversation_id, owner_key),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Chat not found for this client IP.")
