#!/usr/bin/env python3
"""
Install PyTorch compatible with older NVIDIA drivers
"""

import subprocess
import sys

def install_compatible_pytorch():
    print("=== Installing PyTorch compatible with older drivers ===")
    
    # Uninstall current PyTorch
    print("Uninstalling current PyTorch...")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"])
    
    # Install PyTorch 1.13.1 with CUDA 11.6 (compatible with older drivers)
    print("Installing PyTorch 1.13.1 with CUDA 11.6...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", 
        "torch==1.13.1+cu116", 
        "torchvision==0.14.1+cu116", 
        "torchaudio==0.13.1+cu116",
        "--index-url", "https://download.pytorch.org/whl/cu116"
    ])
    
    print("Installation complete!")
    print("Please restart your Python environment and run check_gpu.py again")

if __name__ == "__main__":
    install_compatible_pytorch()

