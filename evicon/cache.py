"""Deterministic SQLite prefix cache for frozen VLM reader calls."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Mapping, Sequence

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prefix_cache (
    cache_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL,
    question_hash TEXT NOT NULL,
    ordered_page_hashes_json TEXT NOT NULL,
    preprocess_hash TEXT NOT NULL,
    decode_hash TEXT NOT NULL,
    seed INTEGER NOT NULL,
    raw_output TEXT NOT NULL,
    visual_tokens INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    batch_size INTEGER,
    generation_wall_ms REAL,
    finish_reason TEXT,
    status TEXT NOT NULL,
    output_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS prefix_replay_lookup ON prefix_cache(question_hash, model_id);
"""


def canonical_json(obj: Any) -> str:
    """Dump obj to compact JSON with sorted keys."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_prefix_cache_key(
    *,
    model_id: str,
    prompt_sha256: str,
    question_hash: str,
    ordered_page_hashes: Sequence[str],
    preprocess_hash: str,
    decode_hash: str,
    seed: int = 42,
) -> str:
    """Hash an ordered prefix call into a SHA-256 cache key."""
    payload = {
        "model_id": model_id,
        "prompt_sha256": prompt_sha256,
        "question_hash": question_hash,
        "ordered_page_hashes": list(ordered_page_hashes),
        "preprocess_hash": preprocess_hash,
        "decode_hash": decode_hash,
        "seed": int(seed),
    }
    return sha256_text(canonical_json(payload))


class PrefixCacheStore:
    """SQLite prefix cache for frozen VLM reader calls."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(str(self.path))) as conn:
                conn.executescript(_SCHEMA)
                conn.commit()

    def _connect(self) -> sqlite3.Connection:
        # Open SQLite in read-only URI mode so concurrent evaluation readers cannot mutate the cache.
        if self.read_only:
            uri = self.path.resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=10.0)
            conn.execute("PRAGMA query_only=ON")
        else:
            conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def get(self, cache_key: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM prefix_cache WHERE cache_key = ?", (cache_key,)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def get_for_replay(
        self, *, model_id: str, question_hash: str, ordered_page_hashes: Sequence[str],
        preprocess_hash: str, decode_hash: str, seed: int,
    ) -> dict[str, Any] | None:
        """Resolve a unique rendered prompt without loading the VLM processor on CPU."""
        sql = """
            SELECT * FROM prefix_cache
            WHERE question_hash = ? AND model_id = ? AND ordered_page_hashes_json = ?
              AND preprocess_hash = ? AND decode_hash = ? AND seed = ?
            LIMIT 2
        """
        args = (question_hash, model_id, canonical_json(list(ordered_page_hashes)),
                preprocess_hash, decode_hash, seed)
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, args).fetchall()
        if not rows:
            return None
        if len(rows) > 1:
            raise ValueError("Ambiguous cached prefix: use a separate cache for each prompt template.")
        row = rows[0]
        expected = compute_prefix_cache_key(
            model_id=model_id, question_hash=question_hash, ordered_page_hashes=ordered_page_hashes,
            prompt_sha256=row["prompt_sha256"], preprocess_hash=preprocess_hash,
            decode_hash=decode_hash, seed=seed,
        )
        if row["cache_key"] != expected:
            raise ValueError("Cached prefix key disagrees with its metadata.")
        return self._row_to_dict(row)

    def get_many(self, keys: Iterable[str]) -> dict[str, dict[str, Any]]:
        key_list = sorted(set(keys))
        if not key_list:
            return {}
        out: dict[str, dict[str, Any]] = {}
        with closing(self._connect()) as conn:
            # Batch lookups in chunks of 256 to stay below SQLite's bound-parameter limit.
            for start in range(0, len(key_list), 256):
                batch = key_list[start : start + 256]
                marks = ",".join("?" for _ in batch)
                for row in conn.execute(
                    f"SELECT * FROM prefix_cache WHERE cache_key IN ({marks})", batch
                ):
                    rec = self._row_to_dict(row)
                    out[rec["cache_key"]] = rec
        return out

    def put_many(self, records: Sequence[Mapping[str, Any]]) -> None:
        if self.read_only:
            raise PermissionError("PrefixCacheStore is opened read-only")
        if not records:
            return
        sql = """
            INSERT OR REPLACE INTO prefix_cache (
                cache_key, model_id, prompt_sha256, question_hash, ordered_page_hashes_json,
                preprocess_hash, decode_hash, seed, raw_output, visual_tokens, prompt_tokens,
                completion_tokens, batch_size, generation_wall_ms, finish_reason, status, output_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        rows = []
        for r in records:
            raw_output = str(r["raw_output"])
            rows.append(
                (
                    str(r["cache_key"]),
                    str(r["model_id"]),
                    str(r["prompt_sha256"]),
                    str(r["question_hash"]),
                    canonical_json(list(r["ordered_page_hashes"])),
                    str(r["preprocess_hash"]),
                    str(r["decode_hash"]),
                    int(r["seed"]),
                    raw_output,
                    r.get("visual_tokens"),
                    r.get("prompt_tokens"),
                    r.get("completion_tokens"),
                    r.get("batch_size"),
                    r.get("generation_wall_ms"),
                    r.get("finish_reason"),
                    str(r.get("status", "success")),
                    sha256_text(raw_output),
                )
            )
        with closing(self._connect()) as conn:
            conn.executemany(sql, rows)
            conn.commit()

    def count(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM prefix_cache").fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "cache_key": row["cache_key"],
            "model_id": row["model_id"],
            "prompt_sha256": row["prompt_sha256"],
            "question_hash": row["question_hash"],
            "ordered_page_hashes": json.loads(row["ordered_page_hashes_json"]),
            "preprocess_hash": row["preprocess_hash"],
            "decode_hash": row["decode_hash"],
            "seed": row["seed"],
            "raw_output": row["raw_output"],
            "visual_tokens": row["visual_tokens"],
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
            "batch_size": row["batch_size"],
            "generation_wall_ms": row["generation_wall_ms"],
            "finish_reason": row["finish_reason"],
            "status": row["status"],
            "output_sha256": row["output_sha256"],
        }
