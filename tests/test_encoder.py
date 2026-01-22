"""
Test BioBERT encoder functionality.
"""
from src.models.encoder import BioBERTEncoder
from src.utils.config import settings
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_encoder():
    """Test BioBERT encoding."""
    logger.info(f"\n{'='*60}")
    logger.info("Testing BioBERT Encoder")
    logger.info(f"{'='*60}\n")
    
    # Initialize encoder (will download model on first run)
    logger.info("Initializing encoder (may take a minute on first run)...")
    encoder = BioBERTEncoder()
    
    logger.info(f"✓ Encoder initialized")
    logger.info(f"  - Embedding dimension: {encoder.embedding_dim}")
    
    # Test single text encoding
    test_text = "CRISPR-Cas9 is a revolutionary gene editing technology."
    
    logger.info(f"\nEncoding single text...")
    start = time.time()
    embedding = encoder.encode(test_text)
    elapsed = time.time() - start
    
    logger.info(f"✓ Single encoding complete")
    logger.info(f"  - Shape: {embedding.shape}")
    logger.info(f"  - Time: {elapsed*1000:.1f}ms")
    logger.info(f"  - Sample values: {embedding[0][:5]}")
    
    # Test batch encoding
    test_texts = [
        "CRISPR-Cas9 is a revolutionary gene editing technology.",
        "Immunotherapy has transformed cancer treatment approaches.",
        "Machine learning models can predict protein structures.",
        "The gut microbiome influences human health in many ways."
    ]
    
    logger.info(f"\nEncoding batch of {len(test_texts)} texts...")
    start = time.time()
    embeddings = encoder.encode(test_texts)
    elapsed = time.time() - start
    
    logger.info(f"✓ Batch encoding complete")
    logger.info(f"  - Shape: {embeddings.shape}")
    logger.info(f"  - Time: {elapsed*1000:.1f}ms")
    logger.info(f"  - Avg per text: {elapsed*1000/len(test_texts):.1f}ms")
    
    # Test semantic similarity
    logger.info(f"\nTesting semantic similarity...")
    
    # Encode a query and some documents
    query = "gene editing"
    docs = [
        "CRISPR-Cas9 is used for gene editing",  # High similarity
        "Cancer immunotherapy uses checkpoint inhibitors",  # Low similarity
        "Genome modification using CRISPR technology"  # High similarity
    ]
    
    query_emb = encoder.encode(query)
    doc_embs = encoder.encode(docs)
    
    # Compute cosine similarity (dot product since normalized)
    similarities = query_emb @ doc_embs.T
    
    logger.info(f"Query: '{query}'")
    for i, (doc, sim) in enumerate(zip(docs, similarities[0])):
        logger.info(f"  Doc {i}: {sim:.3f} - {doc}")
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ Encoder test complete!")
    logger.info(f"{'='*60}\n")
    
    # Return timing for reference
    return elapsed / len(test_texts)


if __name__ == "__main__":
    avg_time = test_encoder()
    
    logger.info(f"\n📊 Performance Summary:")
    logger.info(f"  - Average encoding time: {avg_time*1000:.1f}ms per text")
    logger.info(f"  - This is CPU inference (spec mentions <80ms with ONNX)")
    logger.info(f"  - ONNX quantization would give ~3.5x speedup for production")