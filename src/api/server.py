"""
FastAPI server for BioSearch.
Provides REST API for hybrid search over biomedical documents.
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from pathlib import Path
import logging

from src.models.encoder import BioBERTEncoder
from src.models.vector_index import VectorIndex
from src.models.sparse_index import SparseIndex
from src.models.hybrid_search import HybridSearch, SearchResult
from src.utils.database import get_db_session, DocumentChunk
from src.utils.config import settings

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="BioSearch API",
    description="Hybrid search engine for biomedical documents using BioBERT + BM25",
    version="0.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global search engine (loaded on startup)
search_engine: Optional[HybridSearch] = None


# Pydantic models for API
class SearchRequest(BaseModel):
    """Search query request."""
    query: str = Field(..., min_length=1, max_length=500, description="Search query")
    top_k: int = Field(10, ge=1, le=100, description="Number of results to return")
    strategy: Literal["hybrid", "dense_only", "sparse_only"] = Field(
        "hybrid",
        description="Search strategy"
    )


class ChunkResponse(BaseModel):
    """Single search result."""
    chunk_id: int
    document_id: str
    chunk_index: int
    text: str
    metadata: dict
    score: float
    dense_score: float
    sparse_score: float
    rank: int


class SearchResponse(BaseModel):
    """Search results response."""
    query: str
    strategy: str
    results: List[ChunkResponse]
    total_results: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    indexes_loaded: bool
    vector_index_size: int
    sparse_index_size: int
    database_chunks: int


@app.on_event("startup")
async def startup_event():
    """Load indexes on startup."""
    global search_engine
    
    logger.info("Starting BioSearch API...")
    
    try:
        # Check if indexes exist
        faiss_path = Path(settings.FAISS_INDEX_PATH)
        bm25_path = Path(settings.BM25_INDEX_PATH)
        
        if not faiss_path.exists():
            logger.error(f"FAISS index not found at {faiss_path}")
            logger.error("Please run ingestion pipeline first!")
            return
        
        if not bm25_path.exists():
            logger.error(f"BM25 index not found at {bm25_path}")
            logger.error("Please run ingestion pipeline first!")
            return
        
        # Load encoder
        logger.info("Loading BioBERT encoder...")
        encoder = BioBERTEncoder(device=settings.INFERENCE_DEVICE)
        
        # Load indexes
        logger.info("Loading FAISS vector index...")
        vector_index = VectorIndex.load(faiss_path)
        
        logger.info("Loading BM25 sparse index...")
        sparse_index = SparseIndex.load(bm25_path)
        
        # Initialize search engine
        search_engine = HybridSearch(encoder, vector_index, sparse_index)
        
        logger.info("✅ BioSearch API ready!")
        logger.info(f"  - Vector index: {vector_index.size()} vectors")
        logger.info(f"  - Sparse index: {sparse_index.size()} documents")
        
    except Exception as e:
        logger.error(f"Failed to initialize search engine: {e}")
        raise


@app.get("/", response_model=dict)
async def root():
    """Root endpoint."""
    return {
        "message": "BioSearch API",
        "version": "0.1.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Returns status and index statistics.
    """
    if search_engine is None:
        return HealthResponse(
            status="not_ready",
            indexes_loaded=False,
            vector_index_size=0,
            sparse_index_size=0,
            database_chunks=0
        )
    
    # Get database count
    with get_db_session() as session:
        db_count = session.query(DocumentChunk).count()
    
    return HealthResponse(
        status="healthy",
        indexes_loaded=True,
        vector_index_size=search_engine.vector_index.size(),
        sparse_index_size=search_engine.sparse_index.size(),
        database_chunks=db_count
    )


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search endpoint.
    
    Performs hybrid search combining BioBERT semantic search
    and BM25 keyword search using Reciprocal Rank Fusion.
    """
    if search_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Search engine not ready. Indexes not loaded."
        )
    
    logger.info(f"Search query: '{request.query}' (strategy: {request.strategy})")
    
    try:
        # Perform search
        results = search_engine.search(
            query=request.query,
            top_k=request.top_k,
            strategy=request.strategy
        )
        
        # Fetch full chunk data from database
        chunk_responses = []
        
        with get_db_session() as session:
            for result in results:
                # Get chunk from database
                chunk = session.query(DocumentChunk).filter_by(
                    chunk_id=result.chunk_id
                ).first()
                
                if chunk is None:
                    logger.warning(f"Chunk {result.chunk_id} not found in database")
                    continue
                
                chunk_responses.append(ChunkResponse(
                    chunk_id=chunk.chunk_id,
                    document_id=str(chunk.document_id),
                    chunk_index=chunk.chunk_index,
                    text=chunk.chunk_text,
                    metadata=chunk.chunk_metadata or {},
                    score=result.score,
                    dense_score=result.dense_score,
                    sparse_score=result.sparse_score,
                    rank=result.rank
                ))
        
        return SearchResponse(
            query=request.query,
            strategy=request.strategy,
            results=chunk_responses,
            total_results=len(chunk_responses)
        )
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/document/{document_id}", response_model=dict)
async def get_document(document_id: str):
    """
    Get all chunks for a specific document.
    """
    try:
        with get_db_session() as session:
            chunks = session.query(DocumentChunk).filter_by(
                document_id=document_id
            ).order_by(DocumentChunk.chunk_index).all()
            
            if not chunks:
                raise HTTPException(status_code=404, detail="Document not found")
            
            return {
                "document_id": document_id,
                "total_chunks": len(chunks),
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "chunk_index": c.chunk_index,
                        "text": c.chunk_text,
                        "metadata": c.chunk_metadata
                    }
                    for c in chunks
                ]
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to fetch document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run server
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level="info"
    )