#!/usr/bin/env python3
"""
MLE Hiring Challenge — Incremental Scraper & Sync Engine
Synchronizes support files from disk into the SQLite support_corpus.db,
updating records incrementally by checking file content hashes (SHA-256).
"""

import sys
import os
import hashlib
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.database import IngestionDB
from ingestion.parser import MarkdownDocParser, CorpusValidator
from ingestion.chunker import chunker
from ingestion.embedder import embedder

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def compute_sha256(text):
    """Compute SHA-256 hash of text content to prevent collision and prompt injection corpus poisoning attacks."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

class IncrementalSyncEngine:
    def __init__(self, data_dir=None, db_name="support_corpus.db"):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.data_dir = data_dir or os.path.join(base_dir, "data")
        self.db = IngestionDB(db_name)

    def sync(self):
        """Synchronizes all markdown files under data_dir to the SQLite database."""
        logger.info(f"Starting incremental sync on corpus folder: {self.data_dir}")
        
        if not os.path.exists(self.data_dir):
            logger.error(f"Data directory does not exist: {self.data_dir}")
            return 0, 0, 0

        # Gather files currently on disk
        disk_paths = {}
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if not file.endswith(".md"):
                    continue
                
                abs_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_path, os.path.dirname(self.data_dir))
                # Normalize relative path to forward slashes for cross-platform stability
                rel_path = rel_path.replace("\\", "/")
                
                # Exclude internal files if they reside in data/
                if "support_corpus.db" in rel_path or "test_corpus.db" in rel_path:
                    continue

                disk_paths[rel_path] = abs_path

        # Check if vocabulary is already persisted in DB (Frozen Vocabulary - Option A)
        vocab_dict, idf_dict = self.db.load_vocabulary()
        if vocab_dict:
            embedder.vocab = vocab_dict
            embedder.idf = idf_dict
            logger.info(f"Loaded frozen vocabulary from SQLite database ({len(embedder.vocab)} terms). Skipping fit phase.")
        else:
            logger.info("Vocabulary not found in SQLite database. Performing first-time fit...")
            all_texts = []
            for abs_path in disk_paths.values():
                try:
                    path_to_open = abs_path
                    if os.name == 'nt' and not path_to_open.startswith('\\\\?\\'):
                        path_to_open = '\\\\?\\' + os.path.abspath(path_to_open)
                    with open(path_to_open, "r", encoding="utf-8") as f:
                        all_texts.append(f.read())
                except Exception as e:
                    logger.warning(f"Skipping file read for vocabulary training due to error at {abs_path}: {e}")
            
            embedder.fit(all_texts)
            self.db.save_vocabulary(embedder.vocab, embedder.idf)
            logger.info(f"Embedder trained on {len(all_texts)} files. Vocabulary: {len(embedder.vocab)} terms saved to SQLite.")

        # Gather currently indexed files in SQLite and populate seen_hashes for deduplication
        db_docs = self.db.get_all_documents()
        db_paths = {doc["path"]: doc["file_hash"] for doc in db_docs}
        
        seen_hashes = {}
        for doc in db_docs:
            chash = hashlib.sha256(doc["content"].strip().encode('utf-8')).hexdigest()
            seen_hashes[chash] = doc["path"]

        added_count = 0
        updated_count = 0
        deleted_count = 0

        # Step 1: Process new or modified files on disk
        for rel_path, abs_path in disk_paths.items():
            try:
                # Handle Windows long paths (>260 chars) by prepending UNC prefix
                path_to_open = abs_path
                if os.name == 'nt' and not path_to_open.startswith('\\\\?\\'):
                    path_to_open = '\\\\?\\' + os.path.abspath(path_to_open)
                
                # Read content and calculate hash
                with open(path_to_open, "r", encoding="utf-8") as f:
                    text = f.read()
                
                disk_hash = compute_sha256(text)
                needs_update = False
                
                # Check if document needs update (missing or hash mismatch)
                if rel_path not in db_paths:
                    needs_update = True
                    is_new = True
                elif db_paths[rel_path] != disk_hash:
                    needs_update = True
                    is_new = False
                
                if needs_update:
                    doc_data = MarkdownDocParser.parse_file(abs_path)
                    
                    # Security-aware Corpus Validation check
                    is_valid, reason = CorpusValidator.validate_document(
                        rel_path,
                        doc_data["title"],
                        doc_data["content"],
                        doc_data["frontmatter"],
                        seen_hashes
                    )
                    if not is_valid:
                        logger.warning(f"Corpus Validation FAILED for {rel_path}: {reason}. Skipping document.")
                        if rel_path in db_paths:
                            with self.db._get_connection() as conn:
                                cursor = conn.cursor()
                                cursor.execute("DELETE FROM documents WHERE path = ?", (rel_path,))
                                conn.commit()
                                deleted_count += 1
                        continue
                    
                    # Track content hash for duplicate checks
                    chash = hashlib.sha256(doc_data["content"].strip().encode('utf-8')).hexdigest()
                    seen_hashes[chash] = rel_path
                    
                    company = self._infer_company(rel_path)
                    # Retrieve document date from frontmatter, fall back to actual disk file modification time, or epoch if unavailable
                    last_mod = doc_data["frontmatter"].get("last_updated_iso")
                    if not last_mod:
                        try:
                            mtime = os.path.getmtime(abs_path)
                            from datetime import datetime, timezone
                            last_mod = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                        except Exception:
                            last_mod = "1970-01-01T00:00:00Z"
                    
                    # Run safety analysis on document content
                    safety_analysis = CorpusValidator.analyze_safety(doc_data["content"])

                    doc_metadata = {
                        "path": rel_path,
                        "title": doc_data["title"],
                        "content": doc_data["content"],
                        "company": company,
                        "last_modified": last_mod,
                        "file_hash": disk_hash,
                        "trust_level": safety_analysis["trust_level"],
                        "safety_flag": safety_analysis["safety_flag"],
                        "sanitized_content": safety_analysis["sanitized_text"]
                    }
                    
                    # Chunk document
                    chunks = chunker.chunk_document({
                        "path": rel_path,
                        "title": doc_data["title"],
                        "content": safety_analysis["sanitized_text"],
                        "company": company,
                        "last_modified": last_mod
                    })
                    
                    # Compute embeddings BEFORE starting the DB transaction to minimize write-lock time
                    chunks_list = []
                    for c in chunks:
                        vec_dict = embedder.embed_text(c.text)
                        
                        # Analyze chunk safety specifically
                        c_safety = CorpusValidator.analyze_safety(c.text)
                        
                        chunks_list.append({
                            "chunk_id": c.chunk_id,
                            "text": c.text,
                            "vector": vec_dict,
                            "trust_score": c_safety["trust_score"],
                            "is_poisoned": c_safety["is_poisoned"],
                            "sanitized_text": c_safety["sanitized_text"],
                            "section_header": c.section_header,
                            "breadcrumb": c.breadcrumb,
                            "risk_level": c.risk_level
                        })
                    
                    # Atomically index document and all chunks inside a single SQLite transaction
                    self.db.index_document_transactional(doc_metadata, chunks_list)
                    
                    if is_new:
                        added_count += 1
                    else:
                        updated_count += 1

            except Exception as e:
                logger.error(f"Error syncing file {rel_path}: {e}")

        # Step 2: Remove documents from SQLite that are no longer on disk
        with self.db._get_connection() as conn:
            cursor = conn.cursor()
            for path in db_paths:
                if path not in disk_paths:
                    cursor.execute("DELETE FROM documents WHERE path = ?", (path,))
                    deleted_count += 1
            conn.commit()

        logger.info(f"Sync execution complete! Added: {added_count}, Updated: {updated_count}, Deleted: {deleted_count}")
        return added_count, updated_count, deleted_count

    def _infer_company(self, rel_path):
        """Infer company name from document directory structure."""
        path_lower = rel_path.lower()
        if "data/devplatform/" in path_lower or rel_path.startswith("devplatform/"):
            return "DevPlatform"
        elif "data/claude/" in path_lower or rel_path.startswith("claude/"):
            return "Claude"
        elif "data/visa/" in path_lower or rel_path.startswith("visa/"):
            return "Visa"
        return "Unknown"

if __name__ == "__main__":
    # Test sync engine run
    sync_engine = IncrementalSyncEngine()
    added, updated, deleted = sync_engine.sync()
    print(f"\nFinal sync summary - Added: {added}, Updated: {updated}, Deleted: {deleted}")
