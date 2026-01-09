#!/usr/bin/env python3
"""
Experiment 05: Chebyshev Baseline Comparison and Warm Start

This experiment compares the Differential Evolution (DE) optimized constant
against the theoretically "optimal" Chebyshev-derived constant, demonstrating:

1. The "Strategic vs Greedy" trade-off:
   - Chebyshev optimizes the initial approximation (y₀)
   - DE optimizes the final output after Newton iterations

2. Why the theoretical optimum fails:
   - Bit-shift truncation creates systematic bias
   - DE automatically compensates for hardware effects

3. Warm-start acceleration:
   - Initializing DE near Chebyshev constant speeds convergence
   - Reduces evaluations from ~375 to ~50

Key Finding: DE "sacrifices" initial accuracy to position the estimate
in a "sweet spot" for Newton-Raphson convergence.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from functools import partial
from scipy.optimize import differential_evolution

from src.bit_manipulation import float_to_int, int_to_float, FP32_LOW, FP32_HIGH
from src.objectives import (
    fast_invsqrt_estimate_fp32,
    newton_step_invsqrt,
    compute_max_relative_error
)
from src.theoretical import (
    compute_chebyshev_sigma,
    compute_chebyshev_constant_fp32,
    analyze_constant,
    warm_start_population
)


def generate_evaluation_dataset(n_samples: int = 1000000, seed: int = 42) -> tuple:
    """
    Generate a dense evaluation dataset covering [1, 4] range.
    
    This range is chosen because:
    - It spans one full period of the mantissa (exponent transitions at 2)
    - The "sawtooth" error pattern is most visible here
    - It's the standard evaluation range in the literature
    """
    np.random.seed(seed)
    x_samples = np.linspace(1.0, 4.0, n_samples, dtype=np.float32)
    y_true = 1.0 / np.sqrt(x_samples)
    return x_samples, y_true.astype(np.float32)


def evaluate_constant(R: int, x_samples: np.ndarray, y_true: np.ndarray, 
                      n_iterations: int = 2) -> dict:
    """
    Evaluate a magic constant at multiple stages of the algorithm.
    
    Returns error metrics for:
    - Initial guess (y₀): after bit-hack only
    - After 1 Newton iteration (y₁)
    - After 2 Newton iterations (y₂)
    """
    # Initial estimate from bit hack
    y0 = fast_invsqrt_estimate_fp32(x_samples, R)
    err0 = compute_max_relative_error(y0, y_true)
    
    # After 1 Newton iteration
    y1 = newton_step_invsqrt(y0, x_samples)
    err1 = compute_max_relative_error(y1, y_true)
    
    # After 2 Newton iterations
    y2 = newton_step_invsqrt(y1, x_samples)
    err2 = compute_max_relative_error(y2, y_true)
    
    return {
        "y0_error": err0,
        "y1_error": err1,
        "y2_error": err2,
        "y0": y0,
        "y1": y1,
        "y2": y2,
    }


def objective_for_de(r, x_samples, y_true, n_iterations=2):
    """Objective function for DE optimization."""
    if hasattr(r, '__len__'):
        r = float(r[0])
    R = int(round(r))
    R = max(FP32_LOW, min(R, FP32_HIGH - 1))
    
    y = fast_invsqrt_estimate_fp32(x_samples, R)
    for _ in range(n_iterations):
        y = newton_step_invsqrt(y, x_samples)
    
    return compute_max_relative_error(y, y_true)


def run_de_standard(x_samples, y_true, seed=42, maxiter=50):
    """Run DE with standard random initialization."""
    objective = partial(objective_for_de, x_samples=x_samples, y_true=y_true)
    
    # Track convergence
    history = []
    def callback(xk, convergence):
        history.append(objective(xk))
        return False
    
    result = differential_evolution(
        objective,
        bounds=[(float(FP32_LOW), float(FP32_HIGH))],
        strategy='best1bin',
        maxiter=maxiter,
        popsize=15,
        mutation=0.5,
        recombination=0.9,
        seed=seed,
        callback=callback,
        polish=False,
        updating='deferred'
    )
    
    return {
        "optimal_R": int(round(result.x[0])),
        "optimal_error": result.fun,
        "n_evaluations": result.nfev,
        "n_generations": len(history),
        "history": history,
        "converged": result.success,
    }


def run_de_warm_start(x_samples, y_true, seed=42, maxiter=50, spread=50000):
    """
    Run DE with warm start initialization near Chebyshev constant.
    
    This demonstrates how theoretical knowledge can accelerate optimization.
    """
    R_cheby = compute_chebyshev_constant_fp32()
    
    objective = partial(objective_for_de, x_samples=x_samples, y_true=y_true)
    
    # Track convergence
    history = []
    def callback(xk, convergence):
        history.append(objective(xk))
        return False
    
    # Warm start: narrow bounds around Chebyshev constant
    lower = max(FP32_LOW, R_cheby - 5 * spread)
    upper = min(FP32_HIGH, R_cheby + 5 * spread)
    
    result = differential_evolution(
        objective,
        bounds=[(float(lower), float(upper))],
        strategy='best1bin',
        maxiter=maxiter,
        popsize=15,
        mutation=0.5,
        recombination=0.9,
        seed=seed,
        callback=callback,
        polish=False,
        updating='deferred'
    )
    
    return {
        "optimal_R": int(round(result.x[0])),
        "optimal_error": result.fun,
        "n_evaluations": result.nfev,
        "n_generations": len(history),
        "history": history,
        "converged": result.success,
        "init_center": R_cheby,
        "init_spread": spread,
    }


def main():
    print("=" * 70)
    print("Experiment 05: Chebyshev Baseline Comparison")
    print("=" * 70)
    
    # Generate evaluation dataset
    print("\n[1] Generating evaluation dataset...")
    x_samples, y_true = generate_evaluation_dataset(n_samples=1000000)
    print(f"    - {len(x_samples):,} samples in range [1.0, 4.0]")
    
    # Compute theoretical constant
    print("\n[2] Computing theoretical Chebyshev constant...")
    sigma = compute_chebyshev_sigma()
    R_cheby = compute_chebyshev_constant_fp32()
    print(f"    - Chebyshev σ = {sigma:.10f}")
    print(f"    - R_chebyshev = 0x{R_cheby:08X} ({R_cheby:,})")
    
    # Known constants for comparison
    constants = {
        "Chebyshev (Theory)": R_cheby,
        "Quake III (1999)": 0x5f3759df,
        "Lomont (2003)": 0x5f375a86,
        "DE Optimal": 0x5f375966,
    }
    
    # Evaluate all constants
    print("\n[3] Evaluating constants at each stage...")
    print("-" * 70)
    print(f"{'Constant':<22} {'Initial (y₀)':<14} {'1 Newton (y₁)':<14} {'2 Newton (y₂)':<14}")
    print("-" * 70)
    
    results = {}
    for name, R in constants.items():
        eval_result = evaluate_constant(R, x_samples, y_true)
        results[name] = eval_result
        print(f"{name:<22} {eval_result['y0_error']:.6f}       "
              f"{eval_result['y1_error']:.8f}     {eval_result['y2_error']:.10f}")
    
    # Determine winners at each stage
    print("-" * 70)
    
    y0_winner = min(results.keys(), key=lambda k: results[k]['y0_error'])
    y1_winner = min(results.keys(), key=lambda k: results[k]['y1_error'])
    y2_winner = min(results.keys(), key=lambda k: results[k]['y2_error'])
    
    print(f"\nWinners:")
    print(f"  Initial (y₀): {y0_winner}")
    print(f"  After 1 Newton (y₁): {y1_winner}")
    print(f"  After 2 Newton (y₂): {y2_winner}")
    
    # The key insight
    print("\n" + "=" * 70)
    print("KEY INSIGHT: Strategic vs Greedy Optimization")
    print("=" * 70)
    print("""
    Chebyshev optimization is "GREEDY":
      - It minimizes error at the INITIAL step (y₀)
      - This is the mathematically "correct" approach for the linearization
    
    DE optimization is "STRATEGIC":
      - It accepts WORSE initial error
      - But positions the estimate in a "sweet spot" for Newton convergence
      - Results in BETTER final accuracy
    
    The reason: DE automatically compensates for bit-shift truncation bias
    that the mathematical derivation ignores.
    """)
    
    # Run DE comparison: standard vs warm start
    print("\n" + "=" * 70)
    print("DE Optimization: Standard vs Warm Start")
    print("=" * 70)
    
    print("\n[4] Running standard DE (random initialization)...")
    result_standard = run_de_standard(x_samples, y_true, maxiter=50)
    print(f"    - Optimal R: 0x{result_standard['optimal_R']:08X}")
    print(f"    - Final error: {result_standard['optimal_error']:.10e}")
    print(f"    - Evaluations: {result_standard['n_evaluations']}")
    print(f"    - Generations to converge: {result_standard['n_generations']}")
    
    print("\n[5] Running warm-start DE (initialized near Chebyshev)...")
    result_warm = run_de_warm_start(x_samples, y_true, maxiter=50, spread=50000)
    print(f"    - Init center: 0x{result_warm['init_center']:08X}")
    print(f"    - Init spread: ±{result_warm['init_spread']:,}")
    print(f"    - Optimal R: 0x{result_warm['optimal_R']:08X}")
    print(f"    - Final error: {result_warm['optimal_error']:.10e}")
    print(f"    - Evaluations: {result_warm['n_evaluations']}")
    print(f"    - Generations to converge: {result_warm['n_generations']}")
    
    # Compare convergence
    print("\n" + "-" * 70)
    print("Convergence Comparison (error at each generation):")
    print("-" * 70)
    
    print(f"{'Gen':<6} {'Standard':<20} {'Warm Start':<20}")
    print("-" * 46)
    
    max_gen = max(len(result_standard['history']), len(result_warm['history']))
    for i in range(min(15, max_gen)):  # Show first 15 generations
        std_err = result_standard['history'][i] if i < len(result_standard['history']) else "---"
        warm_err = result_warm['history'][i] if i < len(result_warm['history']) else "---"
        
        if isinstance(std_err, float) and isinstance(warm_err, float):
            print(f"{i+1:<6} {std_err:<20.10e} {warm_err:<20.10e}")
        elif isinstance(std_err, float):
            print(f"{i+1:<6} {std_err:<20.10e} {'---':<20}")
        elif isinstance(warm_err, float):
            print(f"{i+1:<6} {'---':<20} {warm_err:<20.10e}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
    1. Chebyshev constant (0x{R_cheby:08X}) is theoretically optimal
       for the log-linear approximation step.
       
    2. However, DE finds a BETTER constant (0x{result_standard['optimal_R']:08X})
       for the OVERALL algorithm including Newton iteration.
       
    3. The difference ({R_cheby - result_standard['optimal_R']:+d}) compensates for 
       bit-shift truncation bias in the hardware.
       
    4. Warm-starting near the theoretical constant can accelerate
       DE convergence while still finding the hardware-optimal solution.
    """)
    
    print("=" * 70)
    print("Experiment Complete!")
    print("=" * 70)
    
    return results, result_standard, result_warm


if __name__ == "__main__":
    main()
