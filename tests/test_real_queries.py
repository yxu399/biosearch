"""
Test with queries relevant to the actual PDF content.
"""
import requests
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_biomedical_queries():
    """Test with biomedical queries matching the corpus."""
    base_url = "http://localhost:8000"
    
    # These queries should match your cancer research PDFs
    queries = [
        "peripheral T-cell lymphoma treatment",
        "chemotherapy relapsed refractory",
        "phase clinical trial outcomes",
        "hepatic steatosis cardiovascular",
        "glucose metabolism diabetes",
    ]
    
    logger.info("\n" + "="*60)
    logger.info("Testing with Content-Relevant Queries")
    logger.info("="*60 + "\n")
    
    for query in queries:
        logger.info(f"\nQuery: '{query}'")
        logger.info("-" * 60)
        
        response = requests.post(
            f"{base_url}/search",
            json={"query": query, "top_k": 3, "strategy": "hybrid"}
        )
        
        data = response.json()
        
        for result in data['results']:
            logger.info(f"{result['rank']}. [Score: {result['score']:.4f}]")
            logger.info(f"   Dense: {result['dense_score']:.3f} | Sparse: {result['sparse_score']:.3f}")
            logger.info(f"   Text: {result['text'][:100]}...")
            logger.info("")


if __name__ == "__main__":
    test_biomedical_queries()
    