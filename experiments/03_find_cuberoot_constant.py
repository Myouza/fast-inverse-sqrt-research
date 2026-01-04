#!/usr/bin/env python3
"""
Experiment 03: Find the Magic Constant for Inverse Cube Root

This experiment demonstrates that the DE optimization method is a 
"Universal Solver" that can find magic constants for any power law function.

Target function: y = x^(-1/3) = 1 / cbrt(x)

The bit-hack formula for inverse cube root:
    y0 = bitcast_float(Magic - bitcast_int(x) // 3)

Newton-Raphson step for f(y) = y^3 - 1/x = 0:
    y_{n+1} = y * (4/3 - (1/3) * x * y^3)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from functools import partial
from src import (
    MagicConstantOptimizer,
    generate_cuberoot_dataset,
    objective_invcuberoot_fp32,
    FP32_LOW,
    FP32_HIGH,
    fast_invcuberoot_estimate_fp32,
    newton_step_invcuberoot
)


def analyze_cuberoot_theory():
    """
    Derive the theoretical magic constant for inverse cube root.
    
    For inverse square root: Magic ≈ (3/2) * 2^23 * (127 - sigma)
    For inverse cube root:   Magic ≈ (4/3) * 2^23 * (127 - sigma)
    
    where sigma is the mantissa linearization adjustment (≈ 0.0450466)
    """
    sigma = 0.0450466  # Empirical constant for log2(1+x) ≈ x + sigma
    
    # For x^(-1/3), the scaling factor changes from 3/2 to 4/3
    # because -1/3 vs -1/2 in the exponent
    
    # Theoretical estimate (this is approximate)
    theoretical = int((4/3) * (2**23) * (127 - sigma))
    
    return theoretical


def main():
    print("=" * 70)
    print("Experiment 03: Finding Magic Constant for Inverse Cube Root")
    print("=" * 70)
    
    # Theoretical analysis
    print("\n[1] Theoretical Analysis...")
    theoretical_magic = analyze_cuberoot_theory()
    print(f"    Theoretical estimate: 0x{theoretical_magic:08x}")
    print(f"    (Based on log-linearization with sigma ≈ 0.045)")
    
    # Generate dataset
    print("\n[2] Generating dataset...")
    x_samples, y_true = generate_cuberoot_dataset(
        n_random=200000,
        exponent_range=(-10, 10),
        log_uniform_range=(1e-3, 1e3),
        seed=42
    )
    print(f"    - Total samples: {len(x_samples):,}")
    print(f"    - Input range: [{x_samples.min():.2e}, {x_samples.max():.2e}]")
    
    # Verify ground truth
    print(f"    - Verifying y_true: y[0] = {y_true[0]:.6f}, x[0]^(-1/3) = {x_samples[0]**(-1/3):.6f}")
    
    # Create objective function
    objective = partial(objective_invcuberoot_fp32, x_samples=x_samples, y_true=y_true, n_iterations=2)
    
    # Initialize optimizer
    print("\n[3] Running Differential Evolution...")
    optimizer = MagicConstantOptimizer(
        population_size=20,  # Slightly larger for potentially more complex landscape
        mutation_factor=0.5,
        crossover_rate=0.9,
        max_generations=100,
        tolerance=1e-4,
        seed=42
    )
    
    result = optimizer.optimize(
        objective_func=objective,
        bounds=(float(FP32_LOW), float(FP32_HIGH))
    )
    
    # Results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"\n    Optimal Magic Constant: {result.optimal_constant_hex}")
    print(f"    Decimal Value:          {result.optimal_constant:,}")
    print(f"    Worst-case Rel. Error:  {result.final_error:.6e}")
    print(f"    Function Evaluations:   {result.n_function_evals}")
    
    # Compare with theoretical
    print("\n" + "-" * 70)
    print("Comparison with Theoretical:")
    print("-" * 70)
    print(f"    Theoretical:  0x{theoretical_magic:08x} (based on log-linearization)")
    print(f"    DE Optimized: {result.optimal_constant_hex}")
    print(f"    Difference:   {abs(result.optimal_constant - theoretical_magic):,} ({abs(result.optimal_constant - theoretical_magic) / result.optimal_constant * 100:.4f}%)")
    
    # Test both constants
    print("\n" + "-" * 70)
    print("Error Comparison:")
    print("-" * 70)
    
    for name, R in [("Theoretical", theoretical_magic), ("DE Optimized", result.optimal_constant)]:
        y = fast_invcuberoot_estimate_fp32(x_samples, R)
        y = newton_step_invcuberoot(y, x_samples)
        y = newton_step_invcuberoot(y, x_samples)
        error = np.max(np.abs(y - y_true) / np.abs(y_true))
        print(f"    {name:15s}: error = {error:.6e}")
    
    # Test with different numbers of Newton iterations
    print("\n" + "-" * 70)
    print("Effect of Newton Iterations (using DE optimal constant):")
    print("-" * 70)
    
    for n_iter in [0, 1, 2, 3]:
        y = fast_invcuberoot_estimate_fp32(x_samples, result.optimal_constant)
        for _ in range(n_iter):
            y = newton_step_invcuberoot(y, x_samples)
        error = np.max(np.abs(y - y_true) / np.abs(y_true))
        print(f"    {n_iter} iterations: error = {error:.6e}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete!")
    print("=" * 70)
    
    return result


if __name__ == "__main__":
    main()
