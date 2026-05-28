#!/usr/bin/env python3
"""
Quick test of semantic retriever integration.
Verifies embeddings load/compute and retrieval works.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

import logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

from core.retrieval.semantic_retriever import SemanticRetriever
from core.retrieval.hybrid import HybridRetriever

def test_semantic_directly():
    """Test semantic retriever in isolation."""
    print("\n" + "="*60)
    print("TEST 1: Semantic Retriever (Direct)")
    print("="*60)
    
    try:
        sr = SemanticRetriever()
        print("✓ Semantic retriever initialized")
        
        # Test query with vocabulary mismatch
        query = "My account was compromised"
        results = sr.search(query, limit=3)
        
        print(f"\nQuery: '{query}'")
        print(f"Found {len(results)} results:")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r.source_url} (score: {r.score:.4f})")
            if r.title:
                print(f"      Title: {r.title}")
        
        if results:
            print("✓ Semantic retrieval working")
            return True
        else:
            print("⚠ No results found (corpus may be empty)")
            return False
            
    except ImportError as e:
        print(f"✗ Import error (sentence-transformers not installed): {e}")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_hybrid_retrieval():
    """Test hybrid retriever with semantic integration."""
    print("\n" + "="*60)
    print("TEST 2: Hybrid Retriever (BM25 + Vector + Semantic)")
    print("="*60)
    
    try:
        hr = HybridRetriever()
        print(f"✓ Hybrid retriever initialized (semantic enabled: {hr._semantic_enabled})")
        
        # Test query
        query = "How do I delete my account"
        company = "DevPlatform"
        results = hr.retrieve(query, company=company, top_k=3)
        
        print(f"\nQuery: '{query}' (Company: {company})")
        print(f"Found {len(results)} results:")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] RRF Score: {r.score:.6f} | {r.source_url}")
            if r.title:
                print(f"      Title: {r.title}")
        
        if results:
            print("✓ Hybrid retrieval working")
            return True
        else:
            print("⚠ No results found (corpus may be empty)")
            return False
            
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("\nSemantic Retrieval Integration Test")
    print("="*60)
    
    # Check if corpus exists
    if not os.path.exists("support_corpus.db"):
        print("\n⚠ Warning: support_corpus.db not found")
        print("  Run the data ingestion pipeline first:")
        print("  python code/core/ingestion/ingest_corpus.py")
        return
    
    results = []
    
    # Test semantic retriever
    results.append(("Semantic Retriever", test_semantic_directly()))
    
    # Test hybrid retriever
    results.append(("Hybrid Retriever", test_hybrid_retrieval()))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    if all(r[1] for r in results):
        print("\n✓ All tests passed! Semantic retrieval is integrated.")
        print("  You can now run: python code/run_agent.py")
    else:
        print("\n⚠ Some tests failed. Check logs above.")

if __name__ == "__main__":
    main()
