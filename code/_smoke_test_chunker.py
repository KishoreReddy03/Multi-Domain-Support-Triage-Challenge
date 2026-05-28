#!/usr/bin/env python3
"""Smoke test: table/list atomicity + MMR deduplication."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from core.ingestion.chunker import (
    SemanticChunker, _split_paragraphs_atomic,
    _TABLE_ROW_RE, _LIST_ITEM_RE, estimate_tokens
)

PASS = "\u2705"
FAIL = "\u274c"

errors = []

# ─── Test 1: Table atomicity ────────────────────────────────────────────────
table_body = (
    "Some intro text here.\n\n"
    "| Column A | Column B | Column C |\n"
    "|----------|----------|----------|\n"
    "| Row 1A   | Row 1B   | Row 1C   |\n"
    "| Row 2A   | Row 2B   | Row 2C   |\n\n"
    "Some closing text here."
)
blocks = _split_paragraphs_atomic(table_body)
table_blocks = [b for b in blocks if _TABLE_ROW_RE.match(b.split("\n")[0])]
print(f"=== Table Atomicity (blocks={len(blocks)}, table_blocks={len(table_blocks)}) ===")
for i, b in enumerate(blocks):
    kind = "TABLE" if _TABLE_ROW_RE.match(b.split("\n")[0]) else "TEXT"
    print(f"  Block {i+1} [{kind}]: {repr(b[:80])}")

# The table must appear as a SINGLE block with all 4 rows intact
assert len(table_blocks) == 1, f"Expected 1 table block, got {len(table_blocks)}"
table_block = table_blocks[0]
assert "Row 2C" in table_block, "Table block must contain all rows"
print(f"{PASS} Table atomicity OK\n")

# ─── Test 2: List atomicity ──────────────────────────────────────────────────
list_body = (
    "Introduction paragraph here.\n\n"
    "1. First step: do this\n"
    "2. Second step: then that\n"
    "3. Third step: finally finish\n\n"
    "Summary paragraph here."
)
blocks2 = _split_paragraphs_atomic(list_body)
list_blocks = [b for b in blocks2 if _LIST_ITEM_RE.match(b.split("\n")[0])]
print(f"=== List Atomicity (blocks={len(blocks2)}, list_blocks={len(list_blocks)}) ===")
for i, b in enumerate(blocks2):
    kind = "LIST" if _LIST_ITEM_RE.match(b.split("\n")[0]) else "TEXT"
    print(f"  Block {i+1} [{kind}]: {repr(b[:80])}")

assert len(list_blocks) == 1, f"Expected 1 list block, got {len(list_blocks)}"
list_block = list_blocks[0]
assert "Third step" in list_block, "List block must contain all items"
print(f"{PASS} List atomicity OK\n")

# ─── Test 3: Full chunk_document with embedded table ────────────────────────
chunker = SemanticChunker()
doc_with_table = {
    "path": "test/table-doc.md",
    "title": "Refund Policy",
    "company": "Visa",
    "last_modified": "2026-05-28",
    "content": (
        "## Refund Rules\n\n"
        "Use the table below for category limits.\n\n"
        "| Category     | Limit | Timeframe  |\n"
        "|--------------|-------|------------|\n"
        "| Standard     | $500  | 30 days    |\n"
        "| Premium      | $2000 | 60 days    |\n"
        "| Enterprise   | None  | 90 days    |\n\n"
        "Contact support for exceptions.\n"
    )
}
chunks = chunker.chunk_document(doc_with_table)
print(f"=== Full Document Chunking ({len(chunks)} chunks) ===")
all_text = " ".join(c.text for c in chunks)
assert "Enterprise" in all_text, "Enterprise row must appear in some chunk"
# Verify no chunk splits the table (each table chunk should contain all rows together)
for ch in chunks:
    if "| Standard" in ch.text:
        assert "| Enterprise" in ch.text, (
            f"Table was split across chunks! Missing Enterprise row in chunk: {repr(ch.text[:200])}"
        )
for ch in chunks:
    print(f"  [{ch.section_header or 'no-header'}] {len(ch.text)} chars | {repr(ch.text[:100])}")
print(f"{PASS} Table not split across chunks\n")

# ─── Test 4: MMR helpers ────────────────────────────────────────────────────
from core.retrieval.vector_retriever import _sparse_cosine, _mmr_deduplicate, RetrievalResult

# Two identical sparse vectors should have cosine similarity of 1.0
vec_a = {1: 0.6, 2: 0.8}
vec_b = {1: 0.6, 2: 0.8}
sim = _sparse_cosine(vec_a, vec_b)
assert abs(sim - 1.0) < 1e-9, f"Expected 1.0, got {sim}"

# Two orthogonal vectors should have cosine similarity of 0.0
vec_c = {3: 1.0}
sim2 = _sparse_cosine(vec_a, vec_c)
assert abs(sim2) < 1e-9, f"Expected 0.0, got {sim2}"
print(f"{PASS} Sparse cosine helpers OK")

# MMR should prefer diverse candidates
def make_result(chunk_id, score):
    return RetrievalResult(
        chunk_id=chunk_id, text="x", score=score,
        source_url="u", source_type="T", retrieval_method="vector"
    )

candidates = [make_result(f"c{i}", 1.0 - i*0.1) for i in range(5)]
# c0 and c1 are near-identical; c2 is diverse
candidate_vecs = {
    "c0": {1: 0.9, 2: 0.4},
    "c1": {1: 0.88, 2: 0.39},  # almost identical to c0
    "c2": {3: 1.0},             # orthogonal
    "c3": {1: 0.5, 3: 0.5},
    "c4": {2: 1.0},
}
q_vec = {1: 0.7, 2: 0.7}
selected = _mmr_deduplicate(candidates, q_vec, candidate_vecs, k=3, mmr_lambda=0.5)
selected_ids = [r.chunk_id for r in selected]
print(f"  MMR selected: {selected_ids}")
# c0 should be first (highest relevance, nothing selected yet)
assert selected_ids[0] == "c0", f"Expected c0 first, got {selected_ids[0]}"
# c1 (near-duplicate of c0) should NOT be second — diversity should win
assert selected_ids[1] != "c1", f"MMR should have avoided near-duplicate c1 as second pick"
print(f"{PASS} MMR deduplication OK\n")

print("=" * 50)
print(f"{PASS} ALL SMOKE TESTS PASSED")
print("=" * 50)
