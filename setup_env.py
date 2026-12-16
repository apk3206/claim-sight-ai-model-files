import sys
import os

def check_environment():
    print("=== Environment Verification ===")
    print(f"Python Version: {sys.version}")
    
    try:
        import torch
        print(f"PyTorch Version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available: {cuda_available}")
        if cuda_available:
            print(f"GPU Device Count: {torch.cuda.device_count()}")
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch is not installed yet.")

    try:
        import ultralytics
        print(f"Ultralytics YOLO Version: {ultralytics.__version__}")
    except ImportError:
        print("Ultralytics is not installed yet.")

if __name__ == "__main__":
    check_environment()
