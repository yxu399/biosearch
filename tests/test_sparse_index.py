"""
Test BM25 sparse index functionality.
"""
from src.models.sparse_index import SparseIndex
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_sparse_index():
    """Test BM25 keyword search."""
    logger.info(f"\n{'='*60}")
    logger.info("Testing BM25 Sparse Index")
    logger.info(f"{'='*60}\n")
    
    # Create test documents
    documents = [
        "CRISPR-Cas9 is a revolutionary gene editing technology.",
        "Immunotherapy has transformed cancer treatment approaches.",
        "Machine learning models can predict protein structures.",
        "The gut microbiome influences human health in many ways.",
        "Grant R01-CA-12345 funds cancer immunotherapy research.",
        "Clinical trial NCT-98765 studies checkpoint inhibitors."
    ]
    
    chunk_ids = [100, 101, 102, 103, 104, 105]
    
    # Build index
    logger.info("Building BM25 index...")
    index = SparseIndex()
    index.build(documents, chunk_ids)
    logger.info(f"✓ Index built with {index.size()} documents\n")
    
    # Test keyword searches
    test_queries = [
        ("R01-CA-12345", "Exact grant ID match"),
        ("immunotherapy", "Single keyword"),
        ("cancer treatment", "Multi-word phrase"),
        ("CRISPR gene editing", "Multiple keywords"),
        ("NCT-98765", "Clinical trial number"),
    ]
    
    for query, description in test_queries:
        logger.info(f"Query: '{query}' ({description})")
        scores, result_ids = index.search(query, k=3)
        
        for i, (score, chunk_id) in enumerate(zip(scores, result_ids)):
            doc_idx = chunk_ids.index(chunk_id)
            logger.info(f"  {i+1}. [Score: {score:.2f}] (ID: {chunk_id}) {documents[doc_idx][:60]}...")
        logger.info("")
    
    # Test that exact IDs get high scores
    logger.info("Testing exact identifier matching...")
    scores, result_ids = index.search("R01-CA-12345", k=6)
    
    # The document with the exact grant ID should score highest
    top_chunk_id = result_ids[0]
    top_doc_idx = chunk_ids.index(top_chunk_id)
    
    assert "R01-CA-12345" in documents[top_doc_idx], \
        "Exact grant ID should be top result!"
    logger.info("✓ Exact identifier matching works correctly\n")
    
    # Test save/load
    logger.info("Testing save/load...")
    test_path = Path("data/processed/test_bm25.pkl")
    
    index.save(test_path)
    logger.info(f"✓ Saved index to {test_path}")
    
    loaded_index = SparseIndex.load(test_path)
    logger.info(f"✓ Loaded index ({loaded_index.size()} documents)")
    
    # Verify search still works
    scores_before, ids_before = index.search("immunotherapy", k=3)
    scores_after, ids_after = loaded_index.search("immunotherapy", k=3)
    
    assert ids_before == ids_after, "Search results changed after load!"
    logger.info("✓ Search results identical after load\n")
    
    # Clean up
    test_path.unlink()
    logger.info(f"✓ Cleaned up test file")
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ Sparse index test complete!")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    test_sparse_index()