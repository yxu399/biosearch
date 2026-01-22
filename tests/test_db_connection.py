"""
Quick test to verify database connection and schema.
Run this after docker-compose up.
"""
from src.utils.database import init_db, get_db_session, DocumentChunk
from src.utils.config import settings
import uuid

def test_connection():
    """Test basic database connectivity."""
    print(f"Testing connection to: {settings.database_url}")
    
    # Initialize tables
    init_db()
    print("✓ Database tables initialized")
    
    # Test insert
    with get_db_session() as session:
        test_chunk = DocumentChunk(
            document_id=uuid.uuid4(),
            chunk_index=0,
            chunk_text="This is a test chunk from a biomedical paper about CRISPR.",
            chunk_metadata={"page": 1, "filename": "test.pdf"}  # Changed from 'metadata'
        )
        session.add(test_chunk)
        session.commit()
        print(f"✓ Inserted test chunk with chunk_id: {test_chunk.chunk_id}")
    
    # Test query
    with get_db_session() as session:
        count = session.query(DocumentChunk).count()
        print(f"✓ Total chunks in database: {count}")
        
        # Test querying the metadata
        chunks = session.query(DocumentChunk).all()
        for chunk in chunks:
            print(f"  - Chunk {chunk.chunk_id}: {chunk.chunk_metadata}")
    
    print("\n✅ Database connection test passed!")

if __name__ == "__main__":
    test_connection()