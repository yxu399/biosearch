"""
Test PDF extraction and chunking pipeline.
You'll need to add a sample PDF to data/raw_pdfs/ first.
"""
from pathlib import Path
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.text_chunker import TextChunker
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_pdf_pipeline():
    """Test the full PDF → chunks pipeline."""
    
    # Check if we have any PDFs
    pdf_dir = Path("data/raw_pdfs")
    pdf_files = list(pdf_dir.glob("*.pdf"))
    
    if not pdf_files:
        logger.error("No PDF files found in data/raw_pdfs/")
        logger.info("Please add at least one biomedical PDF to test with.")
        return
    
    # Use the first PDF
    test_pdf = pdf_files[0]
    logger.info(f"\n{'='*60}")
    logger.info(f"Testing with: {test_pdf.name}")
    logger.info(f"{'='*60}\n")
    
    # Step 1: Extract text
    extractor = PDFExtractor()
    document = extractor.extract_text(test_pdf)
    
    logger.info(f"✓ Extracted {document['total_pages']} pages")
    logger.info(f"  - Pages with text: {len(document['pages'])}")
    
    # Show sample of first page
    if document['pages']:
        first_page_text = document['pages'][0]['text'][:200]
        logger.info(f"  - First page preview: {first_page_text}...")
    
    # Step 2: Chunk the text
    chunker = TextChunker()
    chunks = chunker.chunk_document(document)
    
    logger.info(f"\n✓ Created {len(chunks)} chunks")
    
    # Show sample chunks
    if chunks:
        logger.info(f"\nSample chunk (index 0):")
        logger.info(f"  Text: {chunks[0]['text'][:150]}...")
        logger.info(f"  Metadata: {chunks[0]['metadata']}")
        
        if len(chunks) > 1:
            logger.info(f"\nSample chunk (index 1):")
            logger.info(f"  Text: {chunks[1]['text'][:150]}...")
            logger.info(f"  Metadata: {chunks[1]['metadata']}")
    
    logger.info(f"\n{'='*60}")
    logger.info("✅ PDF processing pipeline test complete!")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    test_pdf_pipeline()