#!/usr/bin/env python3
"""
Experiment 02: Validate DE Method Using FP16 Brute Force Comparison

This experiment proves that Differential Evolution finds the true global
optimum by comparing it against a brute-force search on the smaller FP16 format.

If both methods produce the same constant, the DE method is validated.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from functools import partial
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', '')
        if desc:
            print(f"{desc}...", end=' ', flush=True)
        result = list(iterable)
        if desc:
            print("done")
        return result
from src import (
    MagicConstantOptimizer,
    generate_fp16_dataset,
    objective_invsqrt_fp16,
    FP16_LOW,
    FP16_HIGH,
    float16_to_int,
    int16_to_float,
    newton_step_invsqrt
)


def brute_force_search_fp16(x_samples: np.ndarray, y_true: np.ndarray, 
                             n_iterations: int = 2) -> tuple:
    """
    Exhaustively search all valid FP16 magic constants to find the global minimum.
    
    Returns:
        Tuple of (best_constant, best_error)
    """
    best_R = None
    best_error = float('inf')
    
    # Valid range for FP16 normal numbers
    # The magic constant should be roughly around 0x59XX for inverse sqrt
    # But we search a reasonable subrange to keep it tractable
    search_start = 0x5000  # Well below expected optimal
    search_end = 0x6000    # Well above expected optimal
    
    print(f"    Searching range: 0x{search_start:04x} to 0x{search_end:04x}")
    print(f"    Total candidates: {search_end - search_start:,}")
    
    for R in tqdm(range(search_start, search_end), desc="    Brute Force"):
        # Compute bit-hack estimate
        I_x = float16_to_int(x_samples)
        I_y = np.uint16(R) - (I_x >> 1)
        y = int16_to_float(I_y)
        
        # Newton iterations
        y = y.astype(np.float32)
        x_f32 = x_samples.astype(np.float32)
        for _ in range(n_iterations):
            y = newton_step_invsqrt(y, x_f32)
        
        # Compute error
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_errors = np.abs(y - y_true) / np.abs(y_true)
            rel_errors = np.where(np.isfinite(rel_errors), rel_errors, 1e3)
        
        error = np.max(rel_errors)
        
        if error < best_error:
            best_error = error
            best_R = R
    
    return best_R, best_error


def main():
    print("=" * 70)
    print("Experiment 02: FP16 Brute Force Validation")
    print("=" * 70)
    
    # Generate FP16 dataset
    print("\n[1] Generating FP16 dataset...")
    x_samples, y_true = generate_fp16_dataset(
        n_random=10000,
        exponent_range=(-5, 5),
        seed=42
    )
    print(f"    - Total samples: {len(x_samples):,}")
    print(f"    - Input range: [{float(x_samples.min()):.2e}, {float(x_samples.max()):.2e}]")
    
    # Method 1: Brute Force Search
    print("\n[2] Running Brute Force Search...")
    bf_constant, bf_error = brute_force_search_fp16(x_samples, y_true, n_iterations=2)
    
    print(f"\n    Brute Force Result:")
    print(f"    - Magic Constant: 0x{bf_constant:04x}")
    print(f"    - Worst-case Error: {bf_error:.6e}")
    
    # Method 2: Differential Evolution
    print("\n[3] Running Differential Evolution...")
    objective = partial(objective_invsqrt_fp16, x_samples=x_samples, y_true=y_true, n_iterations=2)
    
    optimizer = MagicConstantOptimizer(
        population_size=15,
        mutation_factor=0.5,
        crossover_rate=0.9,
        max_generations=50,
        tolerance=1e-4,
        seed=42
    )
    
    # Search in the same range as brute force
    result = optimizer.optimize(
        objective_func=objective,
        bounds=(float(0x5000), float(0x6000))
    )
    
    print(f"\n    DE Result:")
    print(f"    - Magic Constant: 0x{result.optimal_constant:04x}")
    print(f"    - Worst-case Error: {result.final_error:.6e}")
    print(f"    - Function Evaluations: {result.n_function_evals}")
    
    # Validation
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)
    
    match = bf_constant == result.optimal_constant
    
    print(f"\n    Brute Force Constant:  0x{bf_constant:04x}")
    print(f"    DE Constant:           0x{result.optimal_constant:04x}")
    print(f"    Constants Match:       {'✓ YES' if match else '✗ NO'}")
    
    if match:
        print(f"\n    ✓ VALIDATION PASSED: DE found the true global optimum!")
    else:
        # Check if errors are very close (DE might have found equivalent constant)
        error_diff = abs(bf_error - result.final_error)
        if error_diff < 1e-7:
            print(f"\n    ~ NEAR MATCH: Constants differ but errors are equivalent")
            print(f"      Error difference: {error_diff:.2e}")
        else:
            print(f"\n    ✗ VALIDATION FAILED: DE did not find global optimum")
            print(f"      Error difference: {error_diff:.2e}")
    
    # Analyze neighborhood of optimal
    print("\n" + "-" * 70)
    print("Neighborhood Analysis (constants near optimal):")
    print("-" * 70)
    
    for delta in [-2, -1, 0, 1, 2]:
        R = bf_constant + delta
        I_x = float16_to_int(x_samples)
        I_y = np.uint16(R) - (I_x >> 1)
        y = int16_to_float(I_y).astype(np.float32)
        x_f32 = x_samples.astype(np.float32)
        for _ in range(2):
            y = newton_step_invsqrt(y, x_f32)
        error = np.max(np.abs(y - y_true) / np.abs(y_true))
        marker = " <-- optimal" if delta == 0 else ""
        print(f"    0x{R:04x}: error = {error:.6e}{marker}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete!")
    print("=" * 70)
    
    return bf_constant, result.optimal_constant


if __name__ == "__main__":
    main()
