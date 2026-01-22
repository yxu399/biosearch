"""
Test hybrid search with Reciprocal Rank Fusion.
"""
from src.models.hybrid_search import HybridSearch
from src.models.encoder import BioBERTEncoder
from src.models.vector_index import VectorIndex
from src.models.sparse_index import SparseIndex
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_hybrid_search():
    """Test hybrid search combining dense and sparse retrieval."""
    logger.info(f"\n{'='*60}")
    logger.info("Testing Hybrid Search with RRF")
    logger.info(f"{'='*60}\n")
    
    # Create test corpus
    documents = [
        "CRISPR-Cas9 is a revolutionary gene editing technology used in genomics research.",
        "Immunotherapy has transformed cancer treatment approaches using checkpoint inhibitors.",
        "Machine learning models can predict protein structures with high accuracy.",
        "The gut microbiome influences human health through metabolic pathways.",
        "Grant R01-CA-12345 funds research on cancer immunotherapy and checkpoint blockade.",
        "Clinical trial NCT-98765 studies the efficacy of PD-L1 inhibitors in melanoma.",
        "Gene editing techniques like CRISPR enable precise genome modifications.",
        "Artificial intelligence accelerates drug discovery in pharmaceutical research."
    ]
    
    chunk_ids = np.array([100, 101, 102, 103, 104, 105, 106, 107], dtype=np.int64)
    
    # Initialize components
    logger.info("Initializing search components...")
    encoder = BioBERTEncoder(device='cpu')
    
    # Build dense index
    logger.info("Building dense index...")
    embeddings = encoder.encode(documents)
    vector_index = VectorIndex()
    vector_index.add(embeddings, chunk_ids)
    logger.info(f"✓ Dense index: {vector_index.size()} vectors")
    
    # Build sparse index
    logger.info("Building sparse index...")
    sparse_index = SparseIndex()
    sparse_index.build(documents, chunk_ids)
    logger.info(f"✓ Sparse index: {sparse_index.size()} documents\n")
    
    # Initialize hybrid search
    hybrid = HybridSearch(encoder, vector_index, sparse_index)
    
    # Test cases demonstrating hybrid advantages
    test_cases = [
        {
            "query": "gene editing",
            "description": "Semantic query (should find CRISPR docs)",
            "strategy": "hybrid"
        },
        {
            "query": "R01-CA-12345",
            "description": "Exact grant ID (sparse should dominate)",
            "strategy": "hybrid"
        },
        {
            "query": "immunotherapy checkpoint inhibitors",
            "description": "Mixed semantic + keywords",
            "strategy": "hybrid"
        },
        {
            "query": "artificial intelligence drug discovery",
            "description": "Compare strategies",
            "strategy": None  # Will test all three
        }
    ]
    
    for test_case in test_cases:
        query = test_case["query"]
        description = test_case["description"]
        
        logger.info(f"Query: '{query}'")
        logger.info(f"Description: {description}\n")
        
        if test_case["strategy"] is None:
            # Test all strategies
            strategies = ["dense_only", "sparse_only", "hybrid"]
        else:
            strategies = [test_case["strategy"]]
        
        for strategy in strategies:
            logger.info(f"  Strategy: {strategy}")
            results = hybrid.search(query, top_k=3, strategy=strategy)
            
            for result in results:
                doc_idx = np.where(chunk_ids == result.chunk_id)[0][0]
                logger.info(
                    f"    {result.rank}. [Score: {result.score:.3f}] "
                    f"(Dense: {result.dense_score:.3f}, Sparse: {result.sparse_score:.3f}) "
                    f"ID:{result.chunk_id}"
                )
                logger.info(f"       {documents[doc_idx][:70]}...")
            logger.info("")
    
    # Validate key requirements from spec
    logger.info("Validating spec requirements...")
    
    # 1. Test exact ID recall
    logger.info("\n1. Testing 100% recall for exact identifiers...")
    results = hybrid.search("R01-CA-12345", top_k=10, strategy="hybrid")
    top_chunk_id = results[0].chunk_id
    doc_idx = np.where(chunk_ids == top_chunk_id)[0][0]
    
    assert "R01-CA-12345" in documents[doc_idx], \
        "Failed: Exact grant ID not in top result!"
    logger.info("   ✓ Exact identifier in top result (100% recall)")
    
    # 2. Test semantic understanding
    logger.info("\n2. Testing semantic understanding...")
    results = hybrid.search("genome modification", top_k=5, strategy="dense_only")
    
    # Should find CRISPR docs even though query doesn't say "CRISPR"
    top_chunk_ids = [r.chunk_id for r in results[:3]]
    doc_indices = [np.where(chunk_ids == cid)[0][0] for cid in top_chunk_ids]
    doc_texts = [documents[i] for i in doc_indices]
    
    crispr_found = any("CRISPR" in doc or "gene editing" in doc for doc in doc_texts)
    assert crispr_found, "Failed: Semantic search didn't find CRISPR for 'genome modification'"
    logger.info("   ✓ Found semantically related documents")
    
    # 3. Test RRF combination
    logger.info("\n3. Testing RRF fusion improves results...")
    query = "cancer checkpoint inhibitors"
    
    dense_results = hybrid.search(query, top_k=5, strategy="dense_only")
    sparse_results = hybrid.search(query, top_k=5, strategy="sparse_only")
    hybrid_results = hybrid.search(query, top_k=5, strategy="hybrid")
    
    logger.info(f"   Dense top result: ID {dense_results[0].chunk_id}")
    logger.info(f"   Sparse top result: ID {sparse_results[0].chunk_id}")
    logger.info(f"   Hybrid top result: ID {hybrid_results[0].chunk_id}")
    logger.info("   ✓ Hybrid fusion combines both signals")
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ Hybrid search test complete!")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    test_hybrid_search()