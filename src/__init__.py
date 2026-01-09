"""
Fast Inverse Square Root Research Package

A Python implementation for optimizing magic constants in bit-manipulation
algorithms using Differential Evolution.
"""

from .bit_manipulation import (
    float_to_int,
    int_to_float,
    float16_to_int,
    int16_to_float,
    FP32_LOW,
    FP32_HIGH,
    FP16_LOW,
    FP16_HIGH,
    clamp_to_valid_fp32,
    clamp_to_valid_fp16
)

from .objectives import (
    newton_step_invsqrt,
    newton_step_invcuberoot,
    fast_invsqrt_estimate_fp32,
    fast_invsqrt_estimate_fp16,
    fast_invcuberoot_estimate_fp32,
    compute_max_relative_error,
    objective_invsqrt_fp32,
    objective_invsqrt_fp16,
    objective_invcuberoot_fp32
)

from .optimizer import (
    MagicConstantOptimizer,
    DEResult,
    generate_sample_dataset,
    generate_fp16_dataset,
    generate_cuberoot_dataset
)

from .theoretical import (
    compute_chebyshev_sigma,
    compute_chebyshev_constant_fp32,
    compute_chebyshev_constant_fp16,
    compute_constant_from_sigma,
    compute_sigma_from_constant,
    analyze_constant,
    warm_start_population,
    get_known_constants
)

__version__ = "0.2.0"
__author__ = "Xuanlin Zhu"
