#!/usr/bin/env python3
"""
Experiment 01: Find the Optimal FP32 Inverse Square Root Magic Constant

This script reproduces the paper's main result by using Differential Evolution
to find the magic constant 0x5f375966 that minimizes worst-case relative error
for the fast inverse square root algorithm.

Expected output: R* = 0x5f375966 with error ≈ 4.73 × 10^-6
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from functools import partial
from src import (
    MagicConstantOptimizer,
    generate_sample_dataset,
    objective_invsqrt_fp32,
    FP32_LOW,
    FP32_HIGH,
    fast_invsqrt_estimate_fp32,
    newton_step_invsqrt
)


def main():
    print("=" * 70)
    print("Experiment 01: Finding Optimal FP32 Inverse Square Root Magic Constant")
    print("=" * 70)
    
    # Generate dataset as described in the paper
    print("\n[1] Generating dataset...")
    x_samples, y_true = generate_sample_dataset(
        n_random=200000,
        exponent_range=(-10, 10),
        log_uniform_range=(1e-3, 1e3),
        seed=42
    )
    print(f"    - Exponent anchors: 21 samples (2^-10 to 2^10)")
    print(f"    - Log-uniform random: 200,000 samples")
    print(f"    - Total samples: {len(x_samples):,}")
    print(f"    - Input range: [{x_samples.min():.2e}, {x_samples.max():.2e}]")
    
    # Create objective function with fixed dataset
    objective = partial(objective_invsqrt_fp32, x_samples=x_samples, y_true=y_true, n_iterations=2)
    
    # Initialize optimizer with parameters from paper
    print("\n[2] Initializing Differential Evolution optimizer...")
    optimizer = MagicConstantOptimizer(
        population_size=15,
        mutation_factor=0.5,
        crossover_rate=0.9,
        max_generations=50,
        tolerance=1e-3,
        seed=42
    )
    print(f"    - Population size: 15")
    print(f"    - Mutation factor F: 0.5")
    print(f"    - Crossover rate Cr: 0.9")
    print(f"    - Max generations: 50")
    
    # Run optimization
    print("\n[3] Running optimization...")
    print(f"    - Search bounds: [0x{FP32_LOW:08x}, 0x{FP32_HIGH:08x}]")
    
    result = optimizer.optimize(
        objective_func=objective,
        bounds=(float(FP32_LOW), float(FP32_HIGH))
    )
    
    # Print results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"\n    Optimal Magic Constant: {result.optimal_constant_hex}")
    print(f"    Decimal Value:          {result.optimal_constant:,}")
    print(f"    Worst-case Rel. Error:  {result.final_error:.6e}")
    print(f"    Function Evaluations:   {result.n_function_evals}")
    print(f"    Converged:              {result.success}")
    
    # Compare with known constants
    print("\n" + "-" * 70)
    print("Comparison with Known Constants:")
    print("-" * 70)
    
    known_constants = {
        "Quake III (0x5f3759df)": 0x5f3759df,
        "Lomont (0x5f375a86)": 0x5f375a86,
        "DE Optimized (0x5f375966)": 0x5f375966,
        "Our Result": result.optimal_constant
    }
    
    for name, R in known_constants.items():
        y = fast_invsqrt_estimate_fp32(x_samples, R)
        y = newton_step_invsqrt(y, x_samples)  # 1st iteration
        y = newton_step_invsqrt(y, x_samples)  # 2nd iteration
        error = np.max(np.abs(y - y_true) / np.abs(y_true))
        print(f"    {name:30s}: error = {error:.6e}")
    
    # Show convergence
    print("\n" + "-" * 70)
    print("Convergence History (selected generations):")
    print("-" * 70)
    
    # Re-run with verbose tracking
    generation_errors = []
    def track_error(xk, convergence):
        error = objective(xk[0])
        generation_errors.append(error)
        return False
    
    from scipy.optimize import differential_evolution
    
    de_result = differential_evolution(
        objective,
        bounds=[(float(FP32_LOW), float(FP32_HIGH))],
        strategy='best1bin',
        maxiter=50,
        popsize=15,
        mutation=0.5,
        recombination=0.9,
        tol=1e-3,
        seed=42,
        callback=track_error,
        disp=False,
        polish=False,
        updating='deferred'
    )
    
    # Print every 5th generation
    for i, err in enumerate(generation_errors):
        if i % 5 == 0 or i == len(generation_errors) - 1:
            print(f"    Generation {i+1:3d}: error = {err:.10e}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete!")
    print("=" * 70)
    
    return result


if __name__ == "__main__":
    main()
