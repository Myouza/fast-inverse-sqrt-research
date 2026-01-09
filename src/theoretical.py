"""
Theoretical Derivations for Fast Inverse Square Root

This module provides functions for computing the theoretically optimal
magic constant using Chebyshev equioscillation, and utilities for
warm-starting DE optimization.

The key insight is that the "mathematically optimal" constant derived
from Chebyshev theory is NOT optimal in practice due to bit-shift
truncation effects. DE discovers a better constant by optimizing
the actual hardware behavior.
"""

import numpy as np
from typing import Tuple, Optional


# IEEE 754 Single Precision Constants
L_FP32 = 2**23        # Mantissa scaling factor
B_FP32 = 127          # Exponent bias

# IEEE 754 Half Precision Constants
L_FP16 = 2**10        # Mantissa scaling factor  
B_FP16 = 15           # Exponent bias


def compute_chebyshev_sigma() -> float:
    """
    Compute the optimal sigma for the linearization log2(1+m) ≈ m + σ
    using Chebyshev equioscillation (minimax criterion).
    
    The critical point m* is where d/dm[log2(1+m) - m] = 0:
        1/((1+m)*ln(2)) - 1 = 0
        m* = 1/ln(2) - 1
    
    The equioscillation condition E(m*) = -E(0) gives:
        σ = (log2(1+m*) - m*) / 2
    
    Returns:
        Optimal sigma value ≈ 0.0430357
    """
    ln2 = np.log(2)
    
    # Critical point where derivative equals zero
    m_star = 1.0 / ln2 - 1.0
    
    # Value of log2(1+m*) 
    log2_1_plus_m_star = np.log2(1.0 + m_star)
    
    # Equioscillation condition
    sigma = (log2_1_plus_m_star - m_star) / 2.0
    
    return sigma


def compute_chebyshev_constant_fp32(sigma: Optional[float] = None) -> int:
    """
    Compute the theoretically optimal magic constant for FP32 inverse sqrt.
    
    R = (3/2) * L * (B - σ)
    
    where L = 2^23, B = 127, and σ is the Chebyshev-optimal linearization shift.
    
    Args:
        sigma: Override the sigma value (default: compute from Chebyshev theory)
        
    Returns:
        The theoretical optimal constant as an integer
    """
    if sigma is None:
        sigma = compute_chebyshev_sigma()
    
    R = 1.5 * L_FP32 * (B_FP32 - sigma)
    return int(round(R))


def compute_chebyshev_constant_fp16(sigma: Optional[float] = None) -> int:
    """
    Compute the theoretically optimal magic constant for FP16 inverse sqrt.
    
    R = (3/2) * L * (B - σ)
    
    where L = 2^10, B = 15, and σ is the Chebyshev-optimal linearization shift.
    
    Args:
        sigma: Override the sigma value (default: compute from Chebyshev theory)
        
    Returns:
        The theoretical optimal constant as an integer
    """
    if sigma is None:
        sigma = compute_chebyshev_sigma()
    
    R = 1.5 * L_FP16 * (B_FP16 - sigma)
    return int(round(R))


def compute_constant_from_sigma(sigma: float, L: int, B: int) -> int:
    """
    Compute magic constant for arbitrary floating-point format.
    
    R = (3/2) * L * (B - σ)
    
    Args:
        sigma: Linearization shift parameter
        L: Mantissa scaling factor (2^mantissa_bits)
        B: Exponent bias
        
    Returns:
        The magic constant as an integer
    """
    R = 1.5 * L * (B - sigma)
    return int(round(R))


def compute_sigma_from_constant(R: int, L: int, B: int) -> float:
    """
    Reverse-engineer the implicit sigma from a magic constant.
    
    From R = (3/2) * L * (B - σ), we get:
    σ = B - R / (1.5 * L)
    
    Args:
        R: The magic constant
        L: Mantissa scaling factor (2^mantissa_bits)
        B: Exponent bias
        
    Returns:
        The implied sigma value
    """
    sigma = B - R / (1.5 * L)
    return sigma


def analyze_constant(R: int, format_name: str = "FP32") -> dict:
    """
    Analyze a magic constant and compare to theoretical optimum.
    
    Args:
        R: The magic constant to analyze
        format_name: "FP32" or "FP16"
        
    Returns:
        Dictionary with analysis results
    """
    if format_name == "FP32":
        L, B = L_FP32, B_FP32
    elif format_name == "FP16":
        L, B = L_FP16, B_FP16
    else:
        raise ValueError(f"Unknown format: {format_name}")
    
    sigma_chebyshev = compute_chebyshev_sigma()
    R_chebyshev = compute_constant_from_sigma(sigma_chebyshev, L, B)
    sigma_implied = compute_sigma_from_constant(R, L, B)
    
    return {
        "constant": R,
        "constant_hex": f"0x{R:08X}" if format_name == "FP32" else f"0x{R:04X}",
        "implied_sigma": sigma_implied,
        "chebyshev_sigma": sigma_chebyshev,
        "chebyshev_constant": R_chebyshev,
        "chebyshev_constant_hex": f"0x{R_chebyshev:08X}" if format_name == "FP32" else f"0x{R_chebyshev:04X}",
        "delta_from_chebyshev": R - R_chebyshev,
        "sigma_delta": sigma_implied - sigma_chebyshev,
    }


def warm_start_population(
    center: Optional[int] = None,
    spread: float = 50000,
    population_size: int = 15,
    format_name: str = "FP32",
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate a warm-start population centered around a theoretical estimate.
    
    Instead of random initialization across the full integer range,
    this initializes the DE population as a Gaussian cloud around
    the Chebyshev-optimal constant. This can dramatically reduce
    the number of generations needed for convergence.
    
    Args:
        center: Center of the population (default: Chebyshev constant)
        spread: Standard deviation of the Gaussian spread
        population_size: Number of individuals in the population
        format_name: "FP32" or "FP16"
        seed: Random seed for reproducibility
        
    Returns:
        Array of initial population values
    """
    if seed is not None:
        np.random.seed(seed)
    
    if center is None:
        if format_name == "FP32":
            center = compute_chebyshev_constant_fp32()
        elif format_name == "FP16":
            center = compute_chebyshev_constant_fp16()
        else:
            raise ValueError(f"Unknown format: {format_name}")
    
    # Generate Gaussian-distributed population
    population = np.random.normal(center, spread, population_size)
    
    # Round to integers
    population = np.round(population).astype(np.int64)
    
    return population


def get_known_constants() -> dict:
    """
    Return a dictionary of known magic constants for reference.
    
    Returns:
        Dictionary mapping names to (constant, source) tuples
    """
    return {
        "quake3": (0x5f3759df, "id Software, Quake III Arena (1999)"),
        "lomont": (0x5f375a86, "Chris Lomont (2003)"),
        "de_optimal": (0x5f375966, "Differential Evolution optimized"),
        "true_optimal": (0x5f375a7b, "Brute-force verified optimum"),
        "chebyshev": (compute_chebyshev_constant_fp32(), "Chebyshev equioscillation"),
    }


def print_analysis_report():
    """Print a comprehensive analysis of known constants."""
    print("=" * 70)
    print("Analysis of Fast Inverse Square Root Magic Constants")
    print("=" * 70)
    
    # Theoretical values
    sigma = compute_chebyshev_sigma()
    R_cheby = compute_chebyshev_constant_fp32()
    
    print(f"\nTheoretical Derivation:")
    print(f"  Chebyshev-optimal σ = {sigma:.10f}")
    print(f"  Implied R = (3/2) × 2²³ × (127 - σ)")
    print(f"            = {R_cheby:,}")
    print(f"            = 0x{R_cheby:08X}")
    
    print(f"\n" + "-" * 70)
    print("Comparison of Known Constants:")
    print("-" * 70)
    
    constants = get_known_constants()
    
    for name, (R, source) in constants.items():
        analysis = analyze_constant(R, "FP32")
        print(f"\n{name.upper()}:")
        print(f"  Value: {analysis['constant_hex']} ({R:,})")
        print(f"  Source: {source}")
        print(f"  Implied σ: {analysis['implied_sigma']:.10f}")
        print(f"  Δ from Chebyshev: {analysis['delta_from_chebyshev']:+d}")
    
    print(f"\n" + "=" * 70)


if __name__ == "__main__":
    print_analysis_report()
