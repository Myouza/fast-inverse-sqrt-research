"""
Objective Functions for Bit-Hack Optimization

This module contains Newton-Raphson refinement steps and error computation
for various inverse power functions (inverse square root, inverse cube root, etc.)
"""

import numpy as np
from .bit_manipulation import (
    float_to_int, int_to_float,
    float16_to_int, int16_to_float,
    clamp_to_valid_fp32, clamp_to_valid_fp16
)


def newton_step_invsqrt(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    One Newton-Raphson iteration for f(y) = 1/y^2 - x = 0
    i.e., solving for y = 1/sqrt(x)
    
    Update: y_{n+1} = y_n * (1.5 - 0.5 * x * y_n^2)
    """
    return y * (1.5 - 0.5 * x * y * y)


def newton_step_invcuberoot(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    One Newton-Raphson iteration for f(y) = 1/y^3 - x = 0
    i.e., solving for y = 1/cbrt(x) = x^(-1/3)
    
    Update: y_{n+1} = y_n * (4/3 - (1/3) * x * y_n^3)
    """
    return y * (4.0/3.0 - (1.0/3.0) * x * y * y * y)


def fast_invsqrt_estimate_fp32(x: np.ndarray, magic: int) -> np.ndarray:
    """
    Compute the initial bit-hack estimate for inverse square root (FP32).
    
    y0 = bitcast_float(magic - (bitcast_int(x) >> 1))
    """
    I_x = float_to_int(x)
    I_y = np.uint32(magic) - (I_x >> 1)
    return int_to_float(I_y)


def fast_invsqrt_estimate_fp16(x: np.ndarray, magic: int) -> np.ndarray:
    """
    Compute the initial bit-hack estimate for inverse square root (FP16).
    """
    I_x = float16_to_int(x)
    I_y = np.uint16(magic) - (I_x >> 1)
    return int16_to_float(I_y)


def fast_invcuberoot_estimate_fp32(x: np.ndarray, magic: int) -> np.ndarray:
    """
    Compute the initial bit-hack estimate for inverse cube root (FP32).
    
    y0 = bitcast_float(magic - bitcast_int(x) // 3)
    
    Note: Integer division by 3 for the exponent scaling.
    """
    I_x = float_to_int(x)
    I_y = np.uint32(magic) - (I_x // 3)
    return int_to_float(I_y)


def compute_max_relative_error(y_approx: np.ndarray, y_true: np.ndarray) -> float:
    """
    Compute the maximum relative error between approximation and ground truth.
    
    Returns max(|y_approx - y_true| / |y_true|)
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_errors = np.abs(y_approx - y_true) / np.abs(y_true)
        # Replace any NaN or Inf with a large penalty
        rel_errors = np.where(np.isfinite(rel_errors), rel_errors, 1e3)
    return float(np.max(rel_errors))


def objective_invsqrt_fp32(r: float, x_samples: np.ndarray, 
                           y_true: np.ndarray, n_iterations: int = 2) -> float:
    """
    Objective function for DE optimization of inverse square root magic constant.
    
    Args:
        r: Continuous candidate for magic constant (may be array from scipy)
        x_samples: Input samples
        y_true: Ground truth 1/sqrt(x)
        n_iterations: Number of Newton-Raphson iterations
        
    Returns:
        Maximum relative error after n_iterations Newton steps
    """
    # Handle scipy passing array
    if hasattr(r, '__len__'):
        r = float(r[0])
    
    # Round and clamp to valid FP32 range
    R = clamp_to_valid_fp32(int(round(r)))
    
    # Initial estimate from bit hack
    y = fast_invsqrt_estimate_fp32(x_samples, R)
    
    # Newton-Raphson refinement
    for _ in range(n_iterations):
        y = newton_step_invsqrt(y, x_samples)
    
    return compute_max_relative_error(y, y_true)


def objective_invsqrt_fp16(r: float, x_samples: np.ndarray,
                           y_true: np.ndarray, n_iterations: int = 2) -> float:
    """
    Objective function for DE optimization of inverse square root magic constant (FP16).
    """
    # Handle scipy passing array
    if hasattr(r, '__len__'):
        r = float(r[0])
    
    R = clamp_to_valid_fp16(int(round(r)))
    
    y = fast_invsqrt_estimate_fp16(x_samples, R)
    
    for _ in range(n_iterations):
        y = newton_step_invsqrt(y, x_samples)
    
    return compute_max_relative_error(y.astype(np.float32), y_true.astype(np.float32))


def objective_invcuberoot_fp32(r: float, x_samples: np.ndarray,
                                y_true: np.ndarray, n_iterations: int = 2) -> float:
    """
    Objective function for DE optimization of inverse cube root magic constant.
    """
    # Handle scipy passing array
    if hasattr(r, '__len__'):
        r = float(r[0])
    
    R = clamp_to_valid_fp32(int(round(r)))
    
    y = fast_invcuberoot_estimate_fp32(x_samples, R)
    
    for _ in range(n_iterations):
        y = newton_step_invcuberoot(y, x_samples)
    
    return compute_max_relative_error(y, y_true)
