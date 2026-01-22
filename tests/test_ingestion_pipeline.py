"""
Test the full ingestion pipeline with sample PDFs.
"""
from src.ingestion.pipeline import IngestionPipeline
from src.utils.config import settings
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_ingestion_pipeline():
    """Test full ingestion pipeline."""
    logger.info("\n" + "="*60)
    logger.info("Testing Full Ingestion Pipeline")
    logger.info("="*60 + "\n")
    
    # Check for PDFs
    pdf_dir = Path(settings.RAW_PDF_DIR)
    pdf_files = list(pdf_dir.glob("*.pdf"))
    
    if not pdf_files:
        logger.error(f"❌ No PDF files found in {pdf_dir}")
        logger.info("\nPlease add at least one biomedical PDF to test with.")
        logger.info(f"Expected location: {pdf_dir.absolute()}")
        return
    
    logger.info(f"Found {len(pdf_files)} PDF file(s) in {pdf_dir}")
    for pdf in pdf_files:
        logger.info(f"  - {pdf.name}")
    
    # Run ingestion
    pipeline = IngestionPipeline()
    pipeline.run(force_rebuild=True)
    
    # Verify outputs
    logger.info("\n" + "="*60)
    logger.info("Verifying Outputs")
    logger.info("="*60 + "\n")
    
    faiss_path = Path(settings.FAISS_INDEX_PATH)
    bm25_path = Path(settings.BM25_INDEX_PATH)
    
    if faiss_path.exists():
        size_mb = faiss_path.stat().st_size / (1024 * 1024)
        logger.info(f"✓ FAISS index exists: {faiss_path}")
        logger.info(f"  Size: {size_mb:.2f} MB")
    else:
        logger.error(f"❌ FAISS index not found: {faiss_path}")
    
    if bm25_path.exists():
        size_mb = bm25_path.stat().st_size / (1024 * 1024)
        logger.info(f"✓ BM25 index exists: {bm25_path}")
        logger.info(f"  Size: {size_mb:.2f} MB")
    else:
        logger.error(f"❌ BM25 index not found: {bm25_path}")
    
    # Check database
    from src.utils.database import get_db_session, DocumentChunk
    with get_db_session() as session:
        count = session.query(DocumentChunk).count()
        logger.info(f"✓ Database contains {count} chunks")
    
    logger.info("\n" + "="*60)
    logger.info("✅ Pipeline test complete!")
    logger.info("="*60 + "\n")


if __name__ == "__main__":
    test_ingestion_pipeline()