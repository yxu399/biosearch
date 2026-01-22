# Debug Log: FAISS Vector Index Segmentation Fault

## Issue Summary

**Date:** 2026-01-22
**Platform:** macOS (Apple Silicon)
**Python Version:** 3.14.2
**Error:** Segmentation fault (exit code 139) when running CPU-only FAISS vector index tests

## Error Symptoms

```bash
(.venv) (base) xu@yxus-mbp biosearch % python -m tests.test_vector_index_cpu
INFO:__main__:Testing FAISS Vector Index (CPU-only)
INFO:src.models.encoder:Loading BioBERT model: pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb
INFO:sentence_transformers.SentenceTransformer:Use pytorch device_name: mps
INFO:src.models.encoder:Model loaded on device: cpu
INFO:__main__:Forced model to CPU
zsh: segmentation fault  python -m tests.test_vector_index_cpu
```

**Key Observation:** The log shows "Use pytorch device_name: mps" followed by "Model loaded on device: cpu", indicating a device mismatch.

## Root Causes

### 1. Incorrect Device Migration Pattern

**Problem:** Moving a model from MPS to CPU after initialization causes internal state corruption.

**Original Code** (src/models/encoder.py):
```python
def __init__(self):
    self.model = SentenceTransformer(settings.BIOBERT_MODEL)  # Loads on MPS
    self.device = 'cpu'
    self.model.to(self.device)  # ❌ Unsafe migration
```

**Why This Fails:**
- `SentenceTransformer` auto-detects MPS on Apple Silicon
- Model weights, optimizer states, and internal buffers get allocated on MPS
- Calling `.to('cpu')` attempts to migrate tensors, but some internal state remains on MPS
- Mixed device states cause memory access violations → segmentation fault

### 2. OpenMP Threading Conflict (macOS Specific)

**Problem:** FAISS and PyTorch both use OpenMP for parallelization, causing thread pool conflicts on macOS.

**Error Indicators:**
- Segmentation fault occurs during tensor operations
- Warning: "resource_tracker: There appear to be 1 leaked semaphore objects"
- Crash happens specifically during `model.encode()` call

**Why This Happens:**
- macOS has strict memory protection compared to Linux
- Multiple OpenMP thread pools compete for CPU resources
- Apple Silicon (ARM64) has different memory ordering than x86_64
- PyTorch's MPS backend can conflict with CPU-based FAISS operations

## Solution

### Fix 1: Specify Device at Initialization

**Changed Code** (src/models/encoder.py):
```python
def __init__(self, device: str = 'cpu'):
    """Initialize the BioBERT model.

    Args:
        device: Device to load model on ('cpu', 'cuda', 'mps')
    """
    logger.info(f"Loading BioBERT model: {settings.BIOBERT_MODEL}")

    self.device = device

    # Load model directly to specified device
    self.model = SentenceTransformer(settings.BIOBERT_MODEL, device=self.device)

    logger.info(f"Model loaded on device: {self.device}")
```

**Key Changes:**
- Accept `device` parameter in constructor
- Pass device directly to `SentenceTransformer()` initialization
- No post-initialization migration needed

### Fix 2: Set OpenMP Thread Limit

**Changed Code** (tests/test_vector_index_cpu.py):
```python
"""
Test FAISS vector index functionality with CPU-only mode.

Note: OMP_NUM_THREADS=1 is required to prevent segmentation faults
on macOS with Apple Silicon when using PyTorch in CPU mode.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # Enable MPS fallback
os.environ['OMP_NUM_THREADS'] = '1'  # Limit OpenMP threads to prevent segfaults
```

**Key Changes:**
- Set `OMP_NUM_THREADS=1` before importing PyTorch
- Prevents OpenMP thread pool conflicts
- Must be set before any PyTorch/FAISS imports

### Fix 3: Update Test Initialization

**Changed Code** (tests/test_vector_index_cpu.py):
```python
# Encode documents - force CPU
logger.info("Encoding documents...")
encoder = BioBERTEncoder(device='cpu')  # ✓ Direct device specification

embeddings = encoder.encode(documents)
```

**Removed Code:**
```python
# ❌ Removed unsafe post-initialization override
if hasattr(encoder.model, 'device'):
    import torch
    encoder.model = encoder.model.to('cpu')
    logger.info("Forced model to CPU")
```

## Verification

### Test Output (Success)
```bash
INFO:__main__:Testing FAISS Vector Index (CPU-only)
INFO:src.models.encoder:Loading BioBERT model: pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb
INFO:sentence_transformers.SentenceTransformer:Load pretrained SentenceTransformer: ...
INFO:src.models.encoder:Model loaded on device: cpu
INFO:__main__:✓ Encoded 6 documents
INFO:__main__:  - Embedding shape: (6, 768)
INFO:__main__:✓ Index initialized (dimension=768)
INFO:__main__:✓ Added 6 vectors

Query: 'gene editing'
  1. [Score: 0.586] (ID: 100) CRISPR-Cas9 is a revolutionary gene editing technology...

INFO:__main__:✅ Vector index test complete!
```

### Run Test
```bash
# Activate virtual environment
source .venv/bin/activate

# Run test
python -m tests.test_vector_index_cpu
```

## Environment Details

### Package Versions
```
faiss-cpu==1.13.2
sentence-transformers==5.2.0
torch==2.10.0
Python==3.14.2
```

### Platform Information
```
Platform: darwin (macOS)
Architecture: arm64 (Apple Silicon)
OS Version: Darwin 25.1.0
```

## Lessons Learned

### 1. Device Management Best Practices
- ✅ **DO:** Specify device during model initialization
- ❌ **DON'T:** Move models between devices after initialization
- ✅ **DO:** Use consistent device throughout the model lifecycle

### 2. macOS-Specific Considerations
- OpenMP threading issues are common on macOS
- Apple Silicon (MPS) requires special handling
- Set environment variables BEFORE importing libraries
- Single-threaded mode is safer for testing

### 3. Debugging Segmentation Faults
- Check for device mismatches in logs
- Look for leaked semaphore warnings
- Test with single-threaded mode first
- Verify library compatibility with Python version

## Related Issues

### If You Encounter Similar Errors

**Symptoms:**
- Segmentation fault during model.encode()
- "leaked semaphore objects" warning
- Crash on macOS but works on Linux

**Quick Fix:**
```python
import os
os.environ['OMP_NUM_THREADS'] = '1'  # Add before any imports

from src.models.encoder import BioBERTEncoder

encoder = BioBERTEncoder(device='cpu')  # Explicit device
```

**Alternative Solutions:**
1. Use MPS device directly (if GPU acceleration is acceptable):
   ```python
   encoder = BioBERTEncoder(device='mps')
   ```

2. Use Docker with Linux environment (avoids macOS-specific issues)

3. Downgrade to Python 3.11 or 3.12 (better library support)

## References

- [PyTorch Device Management](https://pytorch.org/docs/stable/notes/cuda.html)
- [SentenceTransformers Device Handling](https://www.sbert.net/docs/usage/computing_sentence_embeddings.html)
- [FAISS CPU vs GPU](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU)
- [OpenMP on macOS](https://github.com/pytorch/pytorch/issues/78490)

## Files Modified

1. `src/models/encoder.py` - Added device parameter to constructor
2. `tests/test_vector_index_cpu.py` - Added environment variables and updated initialization
