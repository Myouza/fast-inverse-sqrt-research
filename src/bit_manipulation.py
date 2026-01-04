"""
Bit Manipulation Utilities for IEEE 754 Floating-Point Numbers

This module provides helper functions for converting between floating-point
numbers and their integer bit representations, as used in the fast inverse
square root algorithm.
"""

import numpy as np


def float_to_int(x: np.ndarray) -> np.ndarray:
    """
    Reinterpret IEEE 754 single-precision float bits as unsigned 32-bit integer.
    
    Args:
        x: NumPy array of float32 values
        
    Returns:
        NumPy array of uint32 values representing the bit patterns
    """
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def int_to_float(i: np.ndarray) -> np.ndarray:
    """
    Reinterpret unsigned 32-bit integer as IEEE 754 single-precision float.
    
    Args:
        i: NumPy array of uint32 values
        
    Returns:
        NumPy array of float32 values
    """
    return np.asarray(i, dtype=np.uint32).view(np.float32)


def float16_to_int(x: np.ndarray) -> np.ndarray:
    """
    Reinterpret IEEE 754 half-precision float bits as unsigned 16-bit integer.
    
    Args:
        x: NumPy array of float16 values
        
    Returns:
        NumPy array of uint16 values representing the bit patterns
    """
    return np.asarray(x, dtype=np.float16).view(np.uint16)


def int16_to_float(i: np.ndarray) -> np.ndarray:
    """
    Reinterpret unsigned 16-bit integer as IEEE 754 half-precision float.
    
    Args:
        i: NumPy array of uint16 values
        
    Returns:
        NumPy array of float16 values
    """
    return np.asarray(i, dtype=np.uint16).view(np.float16)


# IEEE 754 Single Precision (FP32) Constants
FP32_LOW = 0x00800000   # Smallest positive normal number
FP32_HIGH = 0x7f800000  # Just below infinity

# IEEE 754 Half Precision (FP16) Constants  
FP16_LOW = 0x0400       # Smallest positive normal number (2^-14)
FP16_HIGH = 0x7c00      # Infinity boundary


def clamp_to_valid_fp32(R: int) -> int:
    """Clamp an integer to valid IEEE 754 FP32 normal number range."""
    return max(FP32_LOW, min(R, FP32_HIGH - 1))


def clamp_to_valid_fp16(R: int) -> int:
    """Clamp an integer to valid IEEE 754 FP16 normal number range."""
    return max(FP16_LOW, min(R, FP16_HIGH - 1))
