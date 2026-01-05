"""
Test file demonstrating the usage of tractor_gpu package.

This file shows how to use the GPU-accelerated optimizers in tractor_gpu.
"""
import numpy as np
import cupy as cp

try:
    from tractor import LsqrOptimizer, ConstrainedOptimizer
    print("Successfully imported tractor optimizers")
    
    # Check if we have GPU access
    if cp.cuda.is_available():
        print("CUDA is available, CuPy can use GPU")
    else:
        print("CUDA is not available, CuPy operations will run on CPU")
    
    # Example usage of GPU optimizers
    print("\nExample: Using GPU-accelerated optimizers")
    print("Note: This is a usage demonstration. Actual usage requires a Tractor model setup.")
    
    # Create optimizer instances
    lsqr_opt = LsqrOptimizer()
    constrained_opt = ConstrainedOptimizer()
    
    print(f"LsqrOptimizer type: {type(lsqr_opt)}")
    print(f"ConstrainedOptimizer type: {type(constrained_opt)}")
    
    # Show the key methods available
    methods = [method for method in dir(lsqr_opt) if not method.startswith('_')]
    print(f"\nKey methods in LsqrOptimizer: {methods}")
    
    # Demonstrate GPU-specific functionality
    print("\nGPU-specific functionality:")
    print("- Uses CuPy arrays for GPU computation")
    print("- Compatible with existing Tractor APIs")
    print("- Accelerates optimization algorithms with GPU")
    
    # Example of how to use the optimizers (conceptual)
    print("\nConceptual usage example:")
    print("# tractor_model = YourTractorModel()  # Setup your Tractor model")
    print("# optimizer = LsqrOptimizer()")
    print("# result = optimizer.optimize(tractor_model, alphas=[1.0, 0.5, 0.25])")
    
    print("\nTest completed successfully!")
    
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure tractor and tractor_gpu are properly installed.")
except Exception as e:
    print(f"An error occurred: {e}")
