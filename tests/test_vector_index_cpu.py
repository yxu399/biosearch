"""
Test FAISS vector index functionality with CPU-only mode.

Note: OMP_NUM_THREADS=1 is required to prevent segmentation faults
on macOS with Apple Silicon when using PyTorch in CPU mode.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # Enable MPS fallback
os.environ['OMP_NUM_THREADS'] = '1'  # Limit OpenMP threads to prevent segfaults

from src.models.vector_index import VectorIndex
from src.models.encoder import BioBERTEncoder
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_vector_index():
    """Test FAISS index operations."""
    logger.info(f"\n{'='*60}")
    logger.info("Testing FAISS Vector Index (CPU-only)")
    logger.info(f"{'='*60}\n")
    
    # Create some test documents
    documents = [
        "CRISPR-Cas9 is a revolutionary gene editing technology.",
        "Immunotherapy has transformed cancer treatment approaches.",
        "Machine learning models can predict protein structures.",
        "The gut microbiome influences human health in many ways.",
        "SARS-CoV-2 is the virus that causes COVID-19 disease.",
        "Checkpoint inhibitors unleash the immune system against tumors."
    ]
    
    # Encode documents - force CPU
    logger.info("Encoding documents...")
    encoder = BioBERTEncoder(device='cpu')

    embeddings = encoder.encode(documents)
    logger.info(f"✓ Encoded {len(documents)} documents")
    logger.info(f"  - Embedding shape: {embeddings.shape}")
    
    # Create synthetic chunk IDs (simulating database IDs)
    chunk_ids = np.array([100, 101, 102, 103, 104, 105], dtype=np.int64)
    
    # Initialize index
    logger.info("\nInitializing FAISS index...")
    index = VectorIndex()
    logger.info(f"✓ Index initialized (dimension={index.dimension})")
    
    # Add vectors
    logger.info("\nAdding vectors to index...")
    index.add(embeddings, chunk_ids)
    logger.info(f"✓ Added {index.size()} vectors")
    
    # Test search
    queries = [
        "gene editing",
        "cancer immunotherapy",
        "coronavirus"
    ]
    
    logger.info("\nTesting search...")
    for query_text in queries:
        logger.info(f"\nQuery: '{query_text}'")
        
        # Encode query
        query_emb = encoder.encode(query_text)
        
        # Search
        distances, result_ids = index.search(query_emb, k=3)
        
        # Display results
        for i, (dist, chunk_id) in enumerate(zip(distances[0], result_ids[0])):
            doc_idx = np.where(chunk_ids == chunk_id)[0][0]
            logger.info(f"  {i+1}. [Score: {dist:.3f}] (ID: {chunk_id}) {documents[doc_idx][:60]}...")
    
    # Test save/load
    logger.info("\nTesting save/load...")
    test_path = Path("data/processed/test_index.faiss")
    
    index.save(test_path)
    logger.info(f"✓ Saved index to {test_path}")
    
    # Load and verify
    loaded_index = VectorIndex.load(test_path)
    logger.info(f"✓ Loaded index ({loaded_index.size()} vectors)")
    
    # Verify search still works
    query_emb = encoder.encode("gene editing")
    distances_before, ids_before = index.search(query_emb, k=3)
    distances_after, ids_after = loaded_index.search(query_emb, k=3)
    
    assert np.allclose(distances_before, distances_after), "Search results changed after load!"
    assert np.array_equal(ids_before, ids_after), "IDs changed after load!"
    logger.info("✓ Search results identical after load")
    
    # Clean up
    test_path.unlink()
    logger.info(f"✓ Cleaned up test file")
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ Vector index test complete!")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    test_vector_index()