#!/usr/bin/env python3
"""
MLE Hiring Challenge — SQLite-backed Ingestion Database
Manages local indexing, incremental change tracking, and semantic caching with zero external server dependencies.
"""

import os
import sqlite3
import json
import time
import struct

def serialize_sparse_vector(vec_dict: dict) -> bytes:
    """
    Serializes a sparse vector dict {word_id: weight} into a high-performance compact binary blob.
    Format: 
      - 4-byte header representing elements count N (uint32)
      - N pairs of (4-byte uint32 word_id, 4-byte float weight)
    """
    if not vec_dict:
        return struct.pack("<I", 0)
    N = len(vec_dict)
    data = bytearray(struct.pack("<I", N))
    for w_id, weight in vec_dict.items():
        data.extend(struct.pack("<If", int(w_id), float(weight)))
    return bytes(data)

def deserialize_sparse_vector(blob: bytes) -> dict:
    """
    Deserializes a binary blob back into a sparse vector dict {word_id: weight}.
    """
    if not blob or len(blob) < 4:
        return {}
    N, = struct.unpack("<I", blob[:4])
    if N == 0:
        return {}
    vec_dict = {}
    offset = 4
    element_size = 8
    for _ in range(N):
        if offset + element_size > len(blob):
            break
        w_id, weight = struct.unpack("<If", blob[offset:offset+element_size])
        vec_dict[w_id] = weight
        offset += element_size
    return vec_dict

class IngestionDB:
    def __init__(self, db_name="support_corpus.db"):
        # Resolve the db path relative to the repository root directory
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        # Save DB in the 'data' directory
        db_dir = os.path.join(base_dir, "data")
        os.makedirs(db_dir, exist_ok=True)
        self.db_path = os.path.join(db_dir, db_name)
        self.embedding_version = "tfidf_v3"
        self.chunking_version = "hierarchical_v6"
        self._init_db()
        self._check_versioning()

    def _check_versioning(self):
        """
        Validates database embedding and chunking schema versions.
        If a version mismatch is detected, it wipes tables and triggers a self-healing rebuild
        to avoid silent retrieval corruption from stale incompatible vectors or chunk splits.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS system_metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                """)
                conn.commit()

                cursor.execute("SELECT value FROM system_metadata WHERE key = 'embedding_version'")
                emb_row = cursor.fetchone()
                cursor.execute("SELECT value FROM system_metadata WHERE key = 'chunking_version'")
                chk_row = cursor.fetchone()

                db_emb_ver = emb_row[0] if emb_row else None
                db_chk_ver = chk_row[0] if chk_row else None

                if db_emb_ver != self.embedding_version or db_chk_ver != self.chunking_version:
                    import logging
                    logging.getLogger(__name__).warning(
                        f"Version mismatch detected! DB embedding version: {db_emb_ver} (expected: {self.embedding_version}), "
                        f"DB chunking version: {db_chk_ver} (expected: {self.chunking_version}). Wiping database for clean rebuild."
                    )
                    
                    cursor.execute("DROP TABLE IF EXISTS chunks")
                    cursor.execute("DROP TABLE IF EXISTS documents")
                    cursor.execute("DROP TABLE IF EXISTS vocabulary")
                    cursor.execute("DROP TABLE IF EXISTS semantic_cache")
                    conn.commit()

                    self._init_db()

                    cursor.execute("INSERT OR REPLACE INTO system_metadata (key, value) VALUES ('embedding_version', ?)", (self.embedding_version,))
                    cursor.execute("INSERT OR REPLACE INTO system_metadata (key, value) VALUES ('chunking_version', ?)", (self.chunking_version,))
                    conn.commit()
                    logging.getLogger(__name__).info("Database tables cleared and version metadata successfully updated.")
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(f"Error checking versioning: {e}")

    def _get_connection(self):
        """Get database connection with WAL mode enabled for high thread concurrency and strict foreign keys."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def get_corpus_signature(self) -> str:
        """
        Generates a unique SHA-256 cryptographic signature of the entire corpus indexing state.
        Ensures any document additions, modifications, or deletions invalidate stale caches instantly.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT path, file_hash FROM documents ORDER BY path")
                rows = cursor.fetchall()
                if not rows:
                    return "empty_corpus"
                state_str = "|".join(f"{r[0]}:{r[1]}" for r in rows)
                import hashlib
                return hashlib.sha256(state_str.encode('utf-8')).hexdigest()
        except Exception:
            return "signature_error"

    def _init_db(self):
        """Initializes tables for documents, chunks, and persistent semantic caching."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Documents table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    path TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    company TEXT NOT NULL,
                    last_modified TEXT,
                    file_hash TEXT NOT NULL,
                    trust_level TEXT,
                    safety_flag INTEGER,
                    sanitized_content TEXT
                )
            """)

            # Chunks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_path TEXT NOT NULL,
                    text TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    trust_score REAL,
                    is_poisoned INTEGER,
                    sanitized_text TEXT,
                    section_header TEXT,
                    breadcrumb TEXT,
                    risk_level TEXT DEFAULT 'low',
                    FOREIGN KEY(doc_path) REFERENCES documents(path) ON DELETE CASCADE
                )
            """)
            
            # Cache table (Redis replacement for offline caching)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    key_hash TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    expiry INTEGER NOT NULL
                )
            """)

            # Vocabulary table (trained words and idfs)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vocabulary (
                    word_id INTEGER PRIMARY KEY,
                    word TEXT NOT NULL,
                    idf REAL NOT NULL
                )
            """)

            # Create indexes to speed up retrievals and sweeps (CRITICAL ISSUE #5)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_doc_company ON documents(company)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_docpath ON chunks(doc_path)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_cache_expiry ON semantic_cache(expiry)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_vocabulary_word ON vocabulary(word)")
            
            # Startup proactive cache cleanup sweep (CRITICAL ISSUE #6)
            cursor.execute("DELETE FROM semantic_cache WHERE expiry < ?", (int(time.time()),))
            
            conn.commit()

    def upsert_document(self, path, title, content, company, last_modified, file_hash, trust_level="trusted", safety_flag=0, sanitized_content=None):
        """Upsert a document metadata record with safety isolation parameters into the SQLite registry."""
        if sanitized_content is None:
            sanitized_content = content
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO documents (path, title, content, company, last_modified, file_hash, trust_level, safety_flag, sanitized_content)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    company = excluded.company,
                    last_modified = excluded.last_modified,
                    file_hash = excluded.file_hash,
                    trust_level = excluded.trust_level,
                    safety_flag = excluded.safety_flag,
                    sanitized_content = excluded.sanitized_content
            """, (path, title, content, company, last_modified, file_hash, trust_level, safety_flag, sanitized_content))
            conn.commit()

    def get_document(self, path):
        """Retrieve a single document record by relative path."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT path, title, content, company, last_modified, file_hash, trust_level, safety_flag, sanitized_content FROM documents WHERE path = ?", (path,))
            row = cursor.fetchone()
            if row:
                return {
                    "path": row[0],
                    "title": row[1],
                    "content": row[2],
                    "company": row[3],
                    "last_modified": row[4],
                    "file_hash": row[5],
                    "trust_level": row[6],
                    "safety_flag": row[7],
                    "sanitized_content": row[8]
                }
            return None

    def get_all_documents(self, company=None):
        """Retrieve all indexed documents, optionally filtering by company."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if company:
                cursor.execute("SELECT path, title, content, company, last_modified, file_hash, trust_level, safety_flag, sanitized_content FROM documents WHERE company = ?", (company,))
            else:
                cursor.execute("SELECT path, title, content, company, last_modified, file_hash, trust_level, safety_flag, sanitized_content FROM documents")
            
            rows = cursor.fetchall()
            documents = []
            for row in rows:
                documents.append({
                    "path": row[0],
                    "title": row[1],
                    "content": row[2],
                    "company": row[3],
                    "last_modified": row[4],
                    "file_hash": row[5],
                    "trust_level": row[6],
                    "safety_flag": row[7],
                    "sanitized_content": row[8]
                })
            return documents

    def upsert_chunk(self, chunk_id, doc_path, text, vector_dict, trust_score=1.0, is_poisoned=0, sanitized_text=None, section_header="", breadcrumb="", risk_level="low"):
        """Register or update a document chunk record with safety metadata and its TF-IDF vector."""
        if sanitized_text is None:
            sanitized_text = text
        vec_blob = serialize_sparse_vector(vector_dict)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO chunks (chunk_id, doc_path, text, vector, trust_score, is_poisoned, sanitized_text, section_header, breadcrumb, risk_level)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_path = excluded.doc_path,
                    text = excluded.text,
                    vector = excluded.vector,
                    trust_score = excluded.trust_score,
                    is_poisoned = excluded.is_poisoned,
                    sanitized_text = excluded.sanitized_text,
                    section_header = excluded.section_header,
                    breadcrumb = excluded.breadcrumb,
                    risk_level = excluded.risk_level
            """, (chunk_id, doc_path, text, sqlite3.Binary(vec_blob), trust_score, is_poisoned, sanitized_text, section_header, breadcrumb, risk_level))
            conn.commit()

    def delete_chunks_by_document(self, doc_path):
        """Remove all chunks associated with a specific document."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chunks WHERE doc_path = ?", (doc_path,))
            conn.commit()

    def index_document_transactional(self, doc, chunks):
        """
        Atomically indexes a document metadata record, deletes its old chunks,
        and registers its new chunks inside a single SQLite transaction.
        Guarantees RAG consistency on failure.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                # 1. Upsert document
                cursor.execute("""
                    INSERT INTO documents (path, title, content, company, last_modified, file_hash, trust_level, safety_flag, sanitized_content)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        title = excluded.title,
                        content = excluded.content,
                        company = excluded.company,
                        last_modified = excluded.last_modified,
                        file_hash = excluded.file_hash,
                        trust_level = excluded.trust_level,
                        safety_flag = excluded.safety_flag,
                        sanitized_content = excluded.sanitized_content
                """, (
                    doc["path"],
                    doc["title"],
                    doc["content"],
                    doc["company"],
                    doc["last_modified"],
                    doc["file_hash"],
                    doc.get("trust_level", "trusted"),
                    doc.get("safety_flag", 0),
                    doc.get("sanitized_content", doc["content"])
                ))
                
                # 2. Delete existing chunks associated with this document path
                cursor.execute("DELETE FROM chunks WHERE doc_path = ?", (doc["path"],))
                
                # 3. Insert new chunks in batch
                if chunks:
                    chunk_data = [
                        (
                            c["chunk_id"], 
                            doc["path"], 
                            c["text"], 
                            sqlite3.Binary(serialize_sparse_vector(c["vector"])),
                            c.get("trust_score", 1.0),
                            c.get("is_poisoned", 0),
                            c.get("sanitized_text", c["text"]),
                            c.get("section_header", ""),
                            c.get("breadcrumb", ""),
                            c.get("risk_level", "low")
                        )
                        for c in chunks
                    ]
                    cursor.executemany("""
                        INSERT INTO chunks (chunk_id, doc_path, text, vector, trust_score, is_poisoned, sanitized_text, section_header, breadcrumb, risk_level)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, chunk_data)
                
                conn.commit()
            except Exception as e:
                conn.rollback()
                raise e

    def get_chunks_for_document(self, doc_path):
        """Retrieve all chunk records associated with a specific document."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT chunk_id, doc_path, text, vector, trust_score, is_poisoned, sanitized_text, section_header, breadcrumb, risk_level FROM chunks WHERE doc_path = ?", (doc_path,))
            rows = cursor.fetchall()
            chunks = []
            for row in rows:
                chunks.append({
                    "chunk_id": row[0],
                    "doc_path": row[1],
                    "text": row[2],
                    "vector": deserialize_sparse_vector(row[3]),
                    "trust_score": row[4],
                    "is_poisoned": row[5],
                    "sanitized_text": row[6],
                    "section_header": row[7],
                    "breadcrumb": row[8],
                    "risk_level": row[9] or "low"
                })
            return chunks

    def get_all_chunks(self, company=None):
        """Retrieve all chunk records, optionally filtered by company via joining documents table."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if company:
                cursor.execute("""
                    SELECT c.chunk_id, c.doc_path, c.text, c.vector, d.title, d.company, d.last_modified,
                           c.trust_score, c.is_poisoned, c.sanitized_text, c.section_header, c.breadcrumb, c.risk_level
                    FROM chunks c
                    JOIN documents d ON c.doc_path = d.path
                    WHERE d.company = ?
                """, (company,))
            else:
                cursor.execute("""
                    SELECT c.chunk_id, c.doc_path, c.text, c.vector, d.title, d.company, d.last_modified,
                           c.trust_score, c.is_poisoned, c.sanitized_text, c.section_header, c.breadcrumb, c.risk_level
                    FROM chunks c
                    JOIN documents d ON c.doc_path = d.path
                """)
            
            rows = cursor.fetchall()
            chunks = []
            for row in rows:
                chunks.append({
                    "chunk_id": row[0],
                    "doc_path": row[1],
                    "text": row[2],
                    "vector": deserialize_sparse_vector(row[3]),
                    "title": row[4],
                    "company": row[5],
                    "last_modified": row[6],
                    "trust_score": row[7],
                    "is_poisoned": row[8],
                    "sanitized_text": row[9],
                    "section_header": row[10],
                    "breadcrumb": row[11],
                    "risk_level": row[12] or "low"
                })
            return chunks

    def save_vocabulary(self, vocab_dict, idf_dict):
        """Save vocabulary words and their IDF values to SQLite database."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM vocabulary")
            data = [(w_id, word, idf_dict[w_id]) for word, w_id in vocab_dict.items()]
            cursor.executemany("""
                INSERT INTO vocabulary (word_id, word, idf)
                VALUES (?, ?, ?)
            """, data)
            conn.commit()

    def load_vocabulary(self):
        """Load vocabulary and IDF values from SQLite database."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT word_id, word, idf FROM vocabulary")
            rows = cursor.fetchall()
            vocab_dict = {}
            idf_dict = {}
            for w_id, word, idf in rows:
                vocab_dict[word] = w_id
                idf_dict[w_id] = idf
            return vocab_dict, idf_dict

    def set_cache(self, namespace: str, key: str, json_val: dict, ttl_seconds=86400):
        """
        Set a JSON value in the namespace-isolated and corpus-version-aware cache.
        """
        sig = self.get_corpus_signature()
        full_raw_key = f"{namespace}:{sig}:{key}"
        import hashlib
        key_hash = hashlib.sha256(full_raw_key.encode('utf-8')).hexdigest()
        
        expiry = int(time.time()) + ttl_seconds
        val_str = json.dumps(json_val)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO semantic_cache (key_hash, value, expiry)
                VALUES (?, ?, ?)
                ON CONFLICT(key_hash) DO UPDATE SET
                    value = excluded.value,
                    expiry = excluded.expiry
            """, (key_hash, val_str, expiry))
            conn.commit()

    def get_cache(self, namespace: str, key: str):
        """
        Get a cached value if it exists, matches the current corpus version, and is not expired.
        """
        sig = self.get_corpus_signature()
        full_raw_key = f"{namespace}:{sig}:{key}"
        import hashlib
        key_hash = hashlib.sha256(full_raw_key.encode('utf-8')).hexdigest()
        
        now = int(time.time())
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Proactive global cleanup of all expired cache entries (CRITICAL ISSUE #6)
            try:
                cursor.execute("DELETE FROM semantic_cache WHERE expiry < ?", (now,))
                conn.commit()
            except Exception:
                pass

            cursor.execute("SELECT value, expiry FROM semantic_cache WHERE key_hash = ?", (key_hash,))
            row = cursor.fetchone()
            if row:
                val_str, expiry = row
                if expiry >= now:
                    try:
                        return json.loads(val_str)
                    except Exception:
                        pass
                else:
                    cursor.execute("DELETE FROM semantic_cache WHERE key_hash = ?", (key_hash,))
                    conn.commit()
            return None

    def clear_cache(self):
        """Deletes all entries in the cache."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM semantic_cache")
            conn.commit()

if __name__ == "__main__":
    print("SQLite Ingestion DB Test:")
    db = IngestionDB("test_corpus.db")
    print("Database path:", db.db_path)
    
    # Test document upsert
    db.upsert_document(
        "data/test.md",
        "Test Doc",
        "This is test content.",
        "Claude",
        "2026-05-25",
        "hash123"
    )
    
    doc = db.get_document("data/test.md")
    print("Upserted Doc:", doc)
    
    # Test caching
    db.set_cache("llm_triage", "ticket_123", {"status": "replied", "response": "Yes"}, ttl_seconds=5)
    cached = db.get_cache("llm_triage", "ticket_123")
    print("Cached Value:", cached)
    
    time.sleep(2)
    # Re-verify is active
    print("Cached after 2s:", db.get_cache("llm_triage", "ticket_123"))
    
    # Clean up test DB file
    if os.path.exists(db.db_path):
        try:
            with db._get_connection() as conn:
                conn.execute("PRAGMA journal_mode = DELETE;")
            os.remove(db.db_path)
            for ext in ["-wal", "-shm"]:
                p = db.db_path + ext
                if os.path.exists(p):
                    os.remove(p)
            print("Cleaned up test DB successfully.")
        except Exception:
            pass
