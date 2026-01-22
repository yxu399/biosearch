"""
Benchmark PyTorch vs ONNX performance.
"""
from src.models.encoder import BioBERTEncoder
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def benchmark():
    """Compare PyTorch and ONNX performance."""
    
    test_texts = [
        "CRISPR-Cas9 enables precise genome editing in mammalian cells.",
        "Checkpoint inhibitors have revolutionized cancer immunotherapy treatment.",
        "Machine learning accelerates drug discovery and protein structure prediction.",
    ] * 10  # 30 texts total
    
    logger.info("\n" + "="*60)
    logger.info("Benchmarking PyTorch vs ONNX")
    logger.info("="*60 + "\n")
    
    # Benchmark PyTorch
    logger.info("Testing PyTorch backend...")
    pytorch_encoder = BioBERTEncoder(device='cpu', backend='pytorch')
    
    start = time.time()
    for _ in range(3):  # Warmup
        pytorch_encoder.encode(test_texts[0])
    
    start = time.time()
    pytorch_embeddings = pytorch_encoder.encode(test_texts)
    pytorch_time = time.time() - start
    
    logger.info(f"✓ PyTorch: {pytorch_time*1000:.1f}ms total")
    logger.info(f"  Per text: {pytorch_time*1000/len(test_texts):.1f}ms\n")
    
    # Benchmark ONNX
    logger.info("Testing ONNX backend...")
    try:
        onnx_encoder = BioBERTEncoder(device='cpu', backend='onnx')
        
        start = time.time()
        for _ in range(3):  # Warmup
            onnx_encoder.encode(test_texts[0])
        
        start = time.time()
        onnx_embeddings = onnx_encoder.encode(test_texts)
        onnx_time = time.time() - start
        
        logger.info(f"✓ ONNX: {onnx_time*1000:.1f}ms total")
        logger.info(f"  Per text: {onnx_time*1000/len(test_texts):.1f}ms\n")
        
        # Calculate speedup
        speedup = pytorch_time / onnx_time
        logger.info("="*60)
        logger.info(f"🚀 ONNX Speedup: {speedup:.2f}x")
        logger.info("="*60)
        
    except FileNotFoundError as e:
        logger.error(f"\n❌ {e}")
        logger.info("\nTo use ONNX, first convert the model:")
        logger.info("  python -m src.models.onnx_converter")


if __name__ == "__main__":
    benchmark()