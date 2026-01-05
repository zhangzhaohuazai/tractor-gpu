"""
GPU-accelerated version of the Tractor astronomical image analysis package.

This package provides GPU-accelerated versions of the optimization algorithms
used in the original Tractor package, using CuPy for GPU computation.
"""

from .optimize import Optimizer
from .lsqr_optimizer import LsqrOptimizer
from .constrained_optimizer import ConstrainedOptimizer

__version__ = "1.0.0"
__author__ = "Your Name Here"
__license__ = "MIT"
__all__ = [
    'Optimizer',
    'LsqrOptimizer', 
    'ConstrainedOptimizer'
]