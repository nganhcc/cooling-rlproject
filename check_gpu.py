#!/usr/bin/env python3
"""
Check GPU availability and CUDA support
"""

import torch
import sys

print("=== GPU/CUDA Check ===")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"Current GPU: {torch.cuda.current_device()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("CUDA not available - will use CPU")
    print("Make sure you have:")
    print("1. NVIDIA GPU with CUDA support")
    print("2. CUDA toolkit installed")
    print("3. PyTorch with CUDA support")

# Test tensor operations
print("\n=== Testing Tensor Operations ===")
try:
    # Test CPU
    cpu_tensor = torch.randn(1000, 1000)
    print(f"CPU tensor device: {cpu_tensor.device}")
    
    # Test GPU if available
    if torch.cuda.is_available():
        gpu_tensor = cpu_tensor.cuda()
        print(f"GPU tensor device: {gpu_tensor.device}")
        
        # Test computation
        result = torch.mm(gpu_tensor, gpu_tensor)
        print(f"GPU computation successful: {result.shape}")
    else:
        print("Cannot test GPU operations - CUDA not available")
        
except Exception as e:
    print(f"Error during testing: {e}")
