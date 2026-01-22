"""
Ingestion pipeline: PDF files → searchable indexes + database.
Orchestrates the full processing workflow.
"""
from pathlib import Path
from typing import List, Dict
import uuid
import logging
from tqdm import tqdm

from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.text_chunker import TextChunker
from src.models.encoder import BioBERTEncoder
from src.models.vector_index import VectorIndex
from src.models.sparse_index import SparseIndex
from src.utils.database import get_db_session, DocumentChunk
from src.utils.config import settings
import numpy as np

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Batch ingestion pipeline for PDF documents.
    
    From spec: "Process 400k pages in <6 hours with idempotent design."
    For MVP, we process a smaller corpus but with the same architecture.
    """
    
    def __init__(
        self,
        pdf_dir: Path = None,
        output_dir: Path = None
    ):
        """
        Initialize ingestion pipeline.
        
        Args:
            pdf_dir: Directory containing PDF files
            output_dir: Directory to save generated indexes
        """
        self.pdf_dir = Path(pdf_dir or settings.RAW_PDF_DIR)
        self.output_dir = Path(output_dir or settings.PROCESSED_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        logger.info("Initializing ingestion components...")
        self.pdf_extractor = PDFExtractor()
        self.text_chunker = TextChunker()
        self.encoder = BioBERTEncoder(device=settings.INFERENCE_DEVICE)
        
        logger.info("✓ Ingestion pipeline initialized")
    
    def run(self, force_rebuild: bool = False):
        """
        Run the full ingestion pipeline.
        
        Args:
            force_rebuild: If True, rebuild indexes even if they exist
        """
        logger.info("="*60)
        logger.info("Starting Ingestion Pipeline")
        logger.info("="*60)
        
        # Step 1: Discover PDF files
        pdf_files = self._discover_pdfs()
        if not pdf_files:
            logger.error(f"No PDF files found in {self.pdf_dir}")
            return
        
        logger.info(f"\n📁 Found {len(pdf_files)} PDF files")
        
        # Step 2: Process PDFs to chunks
        all_chunks = self._process_pdfs(pdf_files)
        logger.info(f"✓ Generated {len(all_chunks)} total chunks")
        
        # Step 3: Store in database (idempotent)
        chunk_id_map = self._store_in_database(all_chunks)
        logger.info(f"✓ Stored {len(chunk_id_map)} chunks in database")
        
        # Step 4: Build vector index
        self._build_vector_index(all_chunks, chunk_id_map)
        logger.info(f"✓ Vector index saved to {settings.FAISS_INDEX_PATH}")
        
        # Step 5: Build sparse index
        self._build_sparse_index(all_chunks, chunk_id_map)
        logger.info(f"✓ Sparse index saved to {settings.BM25_INDEX_PATH}")
        
        logger.info("\n" + "="*60)
        logger.info("✅ Ingestion pipeline complete!")
        logger.info("="*60)
    
    def _discover_pdfs(self) -> List[Path]:
        """Find all PDF files in the input directory."""
        pdf_files = sorted(self.pdf_dir.glob("*.pdf"))
        return pdf_files
    
    def _process_pdfs(self, pdf_files: List[Path]) -> List[Dict]:
        """
        Extract text and chunk all PDFs.
        
        Returns:
            List of chunk dictionaries with structure:
            {
                'document_id': UUID,
                'chunk_index': int,
                'text': str,
                'metadata': dict
            }
        """
        all_chunks = []
        
        logger.info("\n📄 Processing PDFs...")
        for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
            try:
                # Generate stable document_id from filename
                # In production, use S3 metadata or content hash
                document_id = uuid.uuid5(
                    uuid.NAMESPACE_DNS, 
                    pdf_path.name
                )
                
                # Extract text
                document = self.pdf_extractor.extract_text(pdf_path)
                
                # Chunk text
                chunks = self.text_chunker.chunk_document(document)
                
                # Add document_id to each chunk
                for chunk in chunks:
                    chunk['document_id'] = document_id
                    all_chunks.append(chunk)
                
            except Exception as e:
                logger.error(f"Failed to process {pdf_path.name}: {e}")
                continue
        
        return all_chunks
    
    def _store_in_database(self, chunks: List[Dict]) -> Dict[str, int]:
        """
        Store chunks in PostgreSQL database.
        Returns mapping of (document_id, chunk_index) -> chunk_id
        
        Uses UPSERT for idempotency (spec requirement).
        """
        logger.info("\n💾 Storing chunks in database...")
        
        chunk_id_map = {}
        
        with get_db_session() as session:
            for chunk in tqdm(chunks, desc="Storing in DB"):
                # Create or update chunk
                db_chunk = session.query(DocumentChunk).filter_by(
                    document_id=chunk['document_id'],
                    chunk_index=chunk['chunk_index']
                ).first()
                
                if db_chunk is None:
                    # Insert new chunk
                    db_chunk = DocumentChunk(
                        document_id=chunk['document_id'],
                        chunk_index=chunk['chunk_index'],
                        chunk_text=chunk['text'],
                        chunk_metadata=chunk['metadata']
                    )
                    session.add(db_chunk)
                    session.flush()  # Get the auto-generated chunk_id
                else:
                    # Update existing chunk (idempotent)
                    db_chunk.chunk_text = chunk['text']
                    db_chunk.chunk_metadata = chunk['metadata']
                
                # Map (document_id, chunk_index) -> chunk_id
                key = f"{chunk['document_id']}_{chunk['chunk_index']}"
                chunk_id_map[key] = db_chunk.chunk_id
            
            session.commit()
        
        return chunk_id_map
    
    def _build_vector_index(self, chunks: List[Dict], chunk_id_map: Dict[str, int]):
        """Build and save FAISS vector index."""
        logger.info("\n🔢 Building vector index...")
        
        # Extract texts and chunk_ids in order
        texts = [chunk['text'] for chunk in chunks]
        chunk_ids = np.array([
            chunk_id_map[f"{chunk['document_id']}_{chunk['chunk_index']}"]
            for chunk in chunks
        ], dtype=np.int64)
        
        # Encode texts
        logger.info("  Encoding texts with BioBERT...")
        embeddings = self.encoder.encode_batch(texts, batch_size=32)
        
        # Build index
        logger.info("  Building FAISS index...")
        vector_index = VectorIndex()
        vector_index.add(embeddings, chunk_ids)
        
        # Save index
        vector_index.save(settings.FAISS_INDEX_PATH)
        logger.info(f"  ✓ Saved {vector_index.size()} vectors")
    
    def _build_sparse_index(self, chunks: List[Dict], chunk_id_map: Dict[str, int]):
        """Build and save BM25 sparse index."""
        logger.info("\n📊 Building sparse index...")
        
        # Extract texts and chunk_ids in order
        texts = [chunk['text'] for chunk in chunks]
        chunk_ids = [
            chunk_id_map[f"{chunk['document_id']}_{chunk['chunk_index']}"]
            for chunk in chunks
        ]
        
        # Build index
        sparse_index = SparseIndex()
        sparse_index.build(texts, chunk_ids)
        
        # Save index
        sparse_index.save(settings.BM25_INDEX_PATH)
        logger.info(f"  ✓ Saved index with {sparse_index.size()} documents")


def main():
    """CLI entry point for ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents into BioSearch"
    )
    parser.add_argument(
        '--pdf-dir',
        type=str,
        default=settings.RAW_PDF_DIR,
        help='Directory containing PDF files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=settings.PROCESSED_DIR,
        help='Directory to save indexes'
    )
    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='Rebuild indexes even if they exist'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run pipeline
    pipeline = IngestionPipeline(
        pdf_dir=args.pdf_dir,
        output_dir=args.output_dir
    )
    pipeline.run(force_rebuild=args.force_rebuild)


if __name__ == "__main__":
    main()