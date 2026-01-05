# Tractor GPU

A GPU-accelerated version of the Tractor astronomical image analysis package. This version leverages CuPy to accelerate the optimization algorithms used in astronomical image fitting, providing significant performance improvements for large-scale astronomical data analysis.

## Overview

This is a GPU-accelerated version of the [Tractor](https://github.com/dstndstn/tractor) astronomical image analysis package. The GPU implementation uses CuPy to accelerate key computational components, particularly in the optimization algorithms, providing faster processing for astronomical image fitting tasks.

The main differences from the original Tractor include:
- GPU-accelerated optimization algorithms using CuPy
- Enhanced performance for large-scale astronomical data
- Compatible with existing Tractor APIs

## Installation

First, make sure you have a CUDA-compatible GPU and the appropriate CUDA toolkit installed.

1. Install CuPy (matching your CUDA version):
```bash
pip install cupy-cuda11x  # For CUDA 11.x
# OR
pip install cupy-cuda12x  # For CUDA 12.x
```

2. Install other dependencies:
```bash
pip install -r requirements.txt
```

3. Install the package:
```bash
pip install -e .
```

## Requirements

- Python >= 3.7
- CuPy >= 10.0.0
- CUDA Toolkit (compatible with your CuPy version)
- NumPy
- SciPy
- Astrometry.net (base Tractor dependency)

## Usage

The GPU version maintains compatibility with the original Tractor API. The optimizers are available in the tractor_gpu package:

```python
import tractor_gpu as tractor
from tractor_gpu import LsqrOptimizer, ConstrainedOptimizer

# Use the GPU optimizers in place of the original ones
optimizer = ConstrainedOptimizer()
# ... rest of your Tractor workflow
```

## Performance Notes

- The GPU acceleration is most beneficial for large datasets with many sources or images
- Memory requirements on GPU may limit the size of problems that can be processed
- For small problems, the CPU version may still be faster due to GPU transfer overhead
- On our testing machine, we observed a speed increase of approximately 50% compared to the original tractor (based on CPU), but actual performance may vary depending on your specific hardware configuration

## Copyright & License
- Copyright 2011-2023 Dustin Lang (Perimeter Institute) & David W. Hogg (NYU/Flatiron)
- Copyright (C) 2026 Xiazhao ZHANG <zhangxz@zhejianglab.org>

- Licensed under GPLv2; see the file LICENSE in the project root directory for details.

- This project is a GPU-accelerated derivative of the Tractor project. All original code from Tractor follows GPLv2, and all newly added/modified code in tractor_gpu also adheres to GPLv2. Derivative works based on tractor_gpu must comply with GPLv2 as well.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request on GitHub.

## Acknowledgments

- Based on the original Tractor package by Dustin Lang and contributors
- GPU acceleration powered by CuPy
