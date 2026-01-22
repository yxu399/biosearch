"""
Configuration management using pydantic-settings.
Loads environment variables from .env file.
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    
    # Model Configuration
    BIOBERT_MODEL: str = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
    MAX_SEQ_LENGTH: int = 512
    EMBEDDING_DIMENSION: int = 768
    INFERENCE_DEVICE: str = "cpu"  
    
    # Chunking
    CHUNK_SIZE: int = 256
    CHUNK_OVERLAP: int = 50
    
    # Search
    RRF_K: int = 60
    DENSE_WEIGHT: float = 0.7
    SPARSE_WEIGHT: float = 0.3
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # Paths
    DATA_DIR: str = "./data"
    RAW_PDF_DIR: str = "./data/raw_pdfs"
    PROCESSED_DIR: str = "./data/processed"
    FAISS_INDEX_PATH: str = "./data/processed/index.faiss"
    BM25_INDEX_PATH: str = "./data/processed/index_bm25.pkl"

    # ONNX Configuration
    USE_ONNX: bool = False
    ONNX_MODEL_PATH: str = "./data/models/biobert_onnx"

    @property
    def database_url(self) -> str:
        """Construct PostgreSQL connection URL."""
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()