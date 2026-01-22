"""
Database connection and ORM models using SQLAlchemy.
Implements the schema from the spec (Section 2.4).
"""
from sqlalchemy import create_engine, Column, Integer, BigInteger, Text, UUID, Index, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from contextlib import contextmanager
import uuid

from .config import settings

# Create engine
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,  # Verify connections before using
    echo=False  # Set to True for SQL debugging
)

# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for models
Base = declarative_base()


class DocumentChunk(Base):
    """
    Represents a chunk of text from a document.
    Matches the schema in spec Section 2.4.
    
    Note: The Python attribute is 'chunk_metadata' but maps to 
    database column 'metadata' to avoid SQLAlchemy reserved name conflict.
    """
    __tablename__ = "document_chunks"
    
    # Composite Primary Key (ensures idempotency)
    document_id = Column(PG_UUID(as_uuid=True), primary_key=True, nullable=False)
    chunk_index = Column(Integer, primary_key=True, nullable=False)
    
    # FAISS mapping ID (auto-increment via database BIGSERIAL)
    # The database sequence handles auto-generation
    chunk_id = Column(
        BigInteger,
        unique=True,
        nullable=False,
        server_default=text("nextval('document_chunks_chunk_id_seq'::regclass)")
    )
    
    # Content
    chunk_text = Column(Text, nullable=False)
    
    # Metadata (flexible JSON)
    # Maps to 'metadata' column in DB, but use 'chunk_metadata' in Python
    chunk_metadata = Column("metadata", JSONB, nullable=True)
    
    def __repr__(self):
        return f"<DocumentChunk(doc={self.document_id}, chunk={self.chunk_index})>"


# Create indexes (if not already in init.sql)
Index('idx_chunk_id', DocumentChunk.chunk_id)
Index('idx_document_id', DocumentChunk.document_id)
Index('idx_metadata', DocumentChunk.chunk_metadata, postgresql_using='gin')


def init_db():
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_db_session():
    """
    Context manager for database sessions.
    Ensures proper cleanup even if errors occur.
    
    Usage:
        with get_db_session() as session:
            result = session.query(DocumentChunk).all()
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_next_chunk_id(session) -> int:
    """
    Get the next available chunk_id for FAISS mapping.
    Used during ingestion to maintain ID consistency.
    """
    result = session.query(DocumentChunk.chunk_id).order_by(
        DocumentChunk.chunk_id.desc()
    ).first()
    
    return (result[0] + 1) if result else 0