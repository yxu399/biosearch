"""
PDF text extraction using PyMuPDF (fitz).
Falls back to pypdf if extraction fails.
"""
import fitz  # PyMuPDF
from pathlib import Path
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class PDFExtractor:
    """
    Extract text from PDF files with metadata.
    Returns structured data: text per page with page numbers.
    """
    
    def extract_text(self, pdf_path: Path) -> Dict[str, any]:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dict with structure:
            {
                'filename': str,
                'total_pages': int,
                'pages': [
                    {'page_num': 1, 'text': 'page content...'},
                    {'page_num': 2, 'text': 'page content...'},
                    ...
                ]
            }
        """
        logger.info(f"Extracting text from: {pdf_path.name}")
        
        try:
            return self._extract_with_pymupdf(pdf_path)
        except Exception as e:
            logger.warning(f"PyMuPDF failed for {pdf_path.name}: {e}")
            logger.info("Falling back to pypdf...")
            try:
                return self._extract_with_pypdf(pdf_path)
            except Exception as e2:
                logger.error(f"Both extractors failed for {pdf_path.name}: {e2}")
                raise
    
    def _extract_with_pymupdf(self, pdf_path: Path) -> Dict:
        """Extract using PyMuPDF (faster, better quality)."""
        doc = fitz.open(pdf_path)
        pages = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            # Skip completely empty pages
            if text.strip():
                pages.append({
                    'page_num': page_num + 1,  # 1-indexed for humans
                    'text': text
                })
        
        doc.close()
        
        return {
            'filename': pdf_path.name,
            'total_pages': len(doc),
            'pages': pages
        }
    
    def _extract_with_pypdf(self, pdf_path: Path) -> Dict:
        """Fallback extractor using pypdf."""
        from pypdf import PdfReader
        
        reader = PdfReader(pdf_path)
        pages = []
        
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            
            if text.strip():
                pages.append({
                    'page_num': page_num + 1,
                    'text': text
                })
        
        return {
            'filename': pdf_path.name,
            'total_pages': len(reader.pages),
            'pages': pages
        }