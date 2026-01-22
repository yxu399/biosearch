"""
Text chunking with sliding window overlap.
Implements the strategy from spec Section Q5.
"""
from typing import List, Dict
from transformers import AutoTokenizer
import logging

from src.utils.config import settings

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Split text into overlapping chunks suitable for BioBERT.
    
    Strategy: Sliding window with 256 tokens per chunk, 50 token overlap.
    This ensures context is preserved across chunk boundaries.
    """
    
    def __init__(self):
        """Initialize with BioBERT tokenizer."""
        logger.info(f"Loading tokenizer: {settings.BIOBERT_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(settings.BIOBERT_MODEL)
        self.chunk_size = settings.CHUNK_SIZE
        self.overlap = settings.CHUNK_OVERLAP
        self.stride = self.chunk_size - self.overlap
        
        logger.info(
            f"Chunker initialized: size={self.chunk_size}, "
            f"overlap={self.overlap}, stride={self.stride}"
        )
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """
        Chunk a document into overlapping segments.
        
        Args:
            document: Output from PDFExtractor with 'pages' list
            
        Returns:
            List of chunks with structure:
            [
                {
                    'chunk_index': 0,
                    'text': 'chunk content...',
                    'metadata': {
                        'filename': 'paper.pdf',
                        'page_start': 1,
                        'page_end': 1,
                        'total_pages': 10
                    }
                },
                ...
            ]
        """
        all_chunks = []
        chunk_index = 0
        
        # Process each page
        for page_data in document['pages']:
            page_num = page_data['page_num']
            text = page_data['text']
            
            # Tokenize the page
            tokens = self.tokenizer.encode(
                text,
                add_special_tokens=False,  # We'll add them during encoding
                truncation=False
            )
            
            # Skip if page is too short
            if len(tokens) < 50:  # Arbitrary minimum
                logger.debug(f"Skipping short page {page_num} ({len(tokens)} tokens)")
                continue
            
            # Create sliding window chunks
            for start_idx in range(0, len(tokens), self.stride):
                end_idx = start_idx + self.chunk_size
                chunk_tokens = tokens[start_idx:end_idx]
                
                # Skip if chunk is too small (edge case at end)
                if len(chunk_tokens) < 50:
                    continue
                
                # Decode back to text
                chunk_text = self.tokenizer.decode(
                    chunk_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )
                
                all_chunks.append({
                    'chunk_index': chunk_index,
                    'text': chunk_text,
                    'metadata': {
                        'filename': document['filename'],
                        'page_num': page_num,  # Track which page this came from
                        'total_pages': document['total_pages'],
                        'token_count': len(chunk_tokens)
                    }
                })
                
                chunk_index += 1
        
        logger.info(
            f"Chunked {document['filename']}: "
            f"{document['total_pages']} pages → {len(all_chunks)} chunks"
        )
        
        return all_chunks