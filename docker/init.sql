-- Initialize the database schema
-- This runs automatically when the container first starts

CREATE TABLE IF NOT EXISTS document_chunks (
    -- Composite Key ensures Idempotency (from spec)
    document_id UUID NOT NULL,
    chunk_index INT NOT NULL,
    
    -- The Mapping ID for FAISS (auto-incrementing)
    chunk_id BIGSERIAL UNIQUE,
    
    -- Content
    chunk_text TEXT NOT NULL,
    
    -- Metadata (flexible JSON structure)
    metadata JSONB,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    PRIMARY KEY (document_id, chunk_index)
);

-- Index for faster lookups by chunk_id (used by FAISS)
CREATE INDEX idx_chunk_id ON document_chunks(chunk_id);

-- Index for faster lookups by document_id
CREATE INDEX idx_document_id ON document_chunks(document_id);

-- GIN index for JSONB metadata queries (optional but useful)
CREATE INDEX idx_metadata ON document_chunks USING GIN(metadata);