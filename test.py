import torch
import sys

def test_gpu():
    print(f"Python Version: {sys.version}")
    print(f"PyTorch Version: {torch.__version__}")
    
    # 1. Check if CUDA is available
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Check your NVIDIA drivers and WSL configuration.")
        sys.exit(1)

    device = torch.device("cuda")
    print(f"GPU Detected: {torch.cuda.get_device_name(0)}")
    
    # 2. Memory Allocation
    # We want 4GB. 
    # Float32 = 4 bytes. 
    # 4GB = 4 * 1024^3 bytes.
    # Elements needed = (4 * 1024^3) / 4 = 1024^3 = 1,073,741,824 elements.
    
    print("Attempting to allocate 4GB of VRAM...")
    
    try:
        # Allocating a tensor of size (1024, 1024, 1024) = 1 billion elements
        # This acts as a stress test for memory allocation
        large_tensor = torch.empty((1024, 1024, 1024), dtype=torch.float32, device=device)
        print("-> Allocation successful.")
        
        # Check memory usage
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"-> Current Memory Allocated: {allocated:.2f} GB")

    except RuntimeError as e:
        print(f"Error: Could not allocate memory. Your GPU might not have 4GB free.\nDetails: {e}")
        sys.exit(1)

    # 3. Compute Test
    print("Starting compute test (Matrix Multiplication)...")
    try:
        # Create two smaller tensors for multiplication to test CUDA cores
        # (Using huge tensors for matmul might time out or OOM on smaller cards)
        a = torch.randn(4096, 4096, device=device)
        b = torch.randn(4096, 4096, device=device)
        
        # Perform multiplication
        c = torch.matmul(a, b)
        
        # Sync to ensure operation is complete before measuring time/success
        torch.cuda.synchronize()
        print("-> Compute successful.")
        print(f"-> Result shape: {c.shape}")
        
    except Exception as e:
        print(f"Compute Error: {e}")
        sys.exit(1)

    print("\nSUCCESS: NVIDIA WSL setup is functioning correctly.")

if __name__ == "__main__":
    test_gpu()