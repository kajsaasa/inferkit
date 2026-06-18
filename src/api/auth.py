"""
API authentication — API key validation and rate limiting.

Supports SQLite (single-node) or Redis (distributed) backends.
"""

import time
import sqlite3
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class APIKey:
    """API key metadata."""
    key_id: str
    name: str
    key_hash: str
    rate_limit: int  # requests per minute
    created_at: float
    is_active: bool = True
    total_requests: int = 0


class AuthManager:
    """
    API key authentication and rate limiting.

    Args:
        db_path: path to SQLite database
        default_rate_limit: default requests/minute for new keys
    """

    def __init__(self, db_path: str = "data/keys.db", default_rate_limit: int = 60):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_rate_limit = default_rate_limit
        self._init_db()

        # In-memory rate limit tracking (per minute windows)
        self._rate_counters: dict[str, list[float]] = {}

    def _init_db(self):
        """Initialize SQLite database."""
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS api_keys (
                key_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                rate_limit INTEGER DEFAULT 60,
                created_at REAL,
                is_active INTEGER DEFAULT 1,
                total_requests INTEGER DEFAULT 0
            )
        """)
        conn.commit()
        conn.close()

    def create_key(self, name: str, rate_limit: int | None = None) -> tuple[str, APIKey]:
        """
        Create a new API key.

        Returns:
            (raw_key, api_key_metadata) — raw_key shown only once
        """
        import secrets
        raw_key = f"ik_{secrets.token_hex(32)}"
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
        key_id = f"key_{secrets.token_hex(8)}"

        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "INSERT INTO api_keys (key_id, name, key_hash, rate_limit, created_at) VALUES (?, ?, ?, ?, ?)",
            (key_id, name, key_hash, rate_limit or self.default_rate_limit, time.time()),
        )
        conn.commit()
        conn.close()

        api_key = APIKey(
            key_id=key_id,
            name=name,
            key_hash=key_hash,
            rate_limit=rate_limit or self.default_rate_limit,
            created_at=time.time(),
        )

        logger.info(f"Created API key: {name} ({key_id})")
        return raw_key, api_key

    def validate(self, raw_key: str) -> APIKey | None:
        """Validate an API key and check rate limits."""
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

        conn = sqlite3.connect(str(self.db_path))
        row = conn.execute(
            "SELECT key_id, name, key_hash, rate_limit, created_at, is_active, total_requests FROM api_keys WHERE key_hash = ?",
            (key_hash,),
        ).fetchone()
        conn.close()

        if not row:
            return None

        api_key = APIKey(
            key_id=row[0], name=row[1], key_hash=row[2],
            rate_limit=row[3], created_at=row[4],
            is_active=bool(row[5]), total_requests=row[6],
        )

        if not api_key.is_active:
            return None

        # Check rate limit
        if not self._check_rate_limit(api_key.key_id, api_key.rate_limit):
            return None

        # Increment request count
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "UPDATE api_keys SET total_requests = total_requests + 1 WHERE key_id = ?",
            (api_key.key_id,),
        )
        conn.commit()
        conn.close()

        return api_key

    def _check_rate_limit(self, key_id: str, limit: int) -> bool:
        """Sliding window rate limiter (per minute)."""
        now = time.time()
        window = 60.0  # 1 minute

        if key_id not in self._rate_counters:
            self._rate_counters[key_id] = []

        # Clean old entries
        self._rate_counters[key_id] = [
            t for t in self._rate_counters[key_id] if now - t < window
        ]

        if len(self._rate_counters[key_id]) >= limit:
            return False

        self._rate_counters[key_id].append(now)
        return True

    def list_keys(self) -> list[dict]:
        """List all API keys (without revealing hashes)."""
        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute(
            "SELECT key_id, name, rate_limit, created_at, is_active, total_requests FROM api_keys"
        ).fetchall()
        conn.close()

        return [
            {
                "key_id": r[0], "name": r[1], "rate_limit": r[2],
                "created_at": r[3], "is_active": bool(r[4]), "total_requests": r[5],
            }
            for r in rows
        ]
