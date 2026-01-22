# BioSearch

Hybrid search engine for biomedical literature combining BioBERT semantic search with BM25 keyword search.

## Features

- **Hybrid Search**: BioBERT + BM25 with Reciprocal Rank Fusion
- **Fast**: FAISS indexing with optional ONNX quantization (3.5x speedup)
- **PDF Processing**: Automatic extraction and intelligent chunking
- **REST API**: FastAPI with interactive docs at `/docs`

## Quick Start

```bash
# 1. Setup
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 2. Start database
cd docker && docker-compose up -d && cd ..

# 3. Add PDFs and ingest
mkdir -p data/raw_pdfs
# Copy PDFs to data/raw_pdfs/
python -m src.ingestion.pipeline

# 4. Start API
python -m src.api.server
```

Visit http://localhost:8000/docs for interactive API documentation.

## API Usage

```bash
# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "CRISPR gene editing", "top_k": 5}'

# Health check
curl http://localhost:8000/health
```

## Configuration

Edit `.env` for custom settings:

```env
# Database
POSTGRES_USER=biosearch_user
POSTGRES_PASSWORD=your_password
POSTGRES_DB=biosearch_db

# Model
BIOBERT_MODEL=pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb
INFERENCE_DEVICE=cpu

# Search
CHUNK_SIZE=256
RRF_K=60
DENSE_WEIGHT=0.7
SPARSE_WEIGHT=0.3
```

## ONNX Optimization

For 3.5x faster inference:

```bash
python -m src.models.onnx_converter
# Set USE_ONNX=true in .env
```

## Project Structure

```
src/
├── api/server.py           # FastAPI application
├── ingestion/
│   ├── pipeline.py         # Ingestion orchestration
│   ├── pdf_extractor.py    # PDF processing
│   └── text_chunker.py     # Document chunking
├── models/
│   ├── encoder.py          # BioBERT encoder
│   ├── vector_index.py     # FAISS index
│   ├── sparse_index.py     # BM25 index
│   ├── hybrid_search.py    # RRF fusion
│   └── onnx_converter.py   # Model optimization
└── utils/
    ├── config.py           # Settings
    └── database.py         # PostgreSQL ORM
```

## Testing

```bash
# Test database
python tests/test_db_connection.py

# Run all tests
pytest tests/ -v

# Benchmark ONNX
python tests/benchmark_onnx.py
```

## Search Strategies

- `hybrid`: BioBERT + BM25 (default, best overall)
- `dense_only`: Semantic search only
- `sparse_only`: Keyword search only

## Requirements

- Python 3.12 (or 3.11)
- Docker & Docker Compose
- 4GB+ RAM

