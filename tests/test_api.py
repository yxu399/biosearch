"""
Test the FastAPI server.
"""
import requests
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_api():
    """Test API endpoints."""
    base_url = "http://localhost:8000"
    
    logger.info("\n" + "="*60)
    logger.info("Testing BioSearch API")
    logger.info("="*60 + "\n")
    
    # Test root endpoint
    logger.info("1. Testing root endpoint...")
    response = requests.get(f"{base_url}/")
    assert response.status_code == 200
    logger.info(f"✓ Root: {response.json()}\n")
    
    # Test health endpoint
    logger.info("2. Testing health endpoint...")
    response = requests.get(f"{base_url}/health")
    assert response.status_code == 200
    health = response.json()
    logger.info(f"✓ Health: {health}")
    logger.info(f"  - Status: {health['status']}")
    logger.info(f"  - Vector index: {health['vector_index_size']} vectors")
    logger.info(f"  - Sparse index: {health['sparse_index_size']} documents")
    logger.info(f"  - Database: {health['database_chunks']} chunks\n")
    
    # Test search queries
    test_queries = [
        ("CRISPR gene editing", "hybrid"),
        ("cancer immunotherapy", "hybrid"),
        ("R01-CA-12345", "sparse_only"),  # If your PDF has a grant ID
    ]
    
    logger.info("3. Testing search...")
    for query, strategy in test_queries:
        logger.info(f"\nQuery: '{query}' (strategy: {strategy})")
        
        response = requests.post(
            f"{base_url}/search",
            json={
                "query": query,
                "top_k": 3,
                "strategy": strategy
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        logger.info(f"  Found {data['total_results']} results:")
        for result in data['results']:
            logger.info(f"    {result['rank']}. [Score: {result['score']:.3f}]")
            logger.info(f"       {result['text'][:80]}...")
    
    logger.info("\n" + "="*60)
    logger.info("✅ API test complete!")
    logger.info("="*60 + "\n")


if __name__ == "__main__":
    logger.info("Make sure the API server is running:")
    logger.info("  python -m src.api.server")
    logger.info("\nWaiting 2 seconds before testing...\n")
    time.sleep(2)
    
    try:
        test_api()
    except requests.exceptions.ConnectionError:
        logger.error("❌ Could not connect to API server!")
        logger.error("Please start the server first:")
        logger.error("  python -m src.api.server")