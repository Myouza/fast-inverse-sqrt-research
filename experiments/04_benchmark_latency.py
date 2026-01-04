#!/usr/bin/env python3
"""
Experiment 04: Performance Benchmark - Simulated Latency

This experiment compares the performance of:
1. Standard library: np.sqrt(x)**-1 or 1.0/np.sqrt(x)
2. Fast inverse square root with bit manipulation

Note: In pure Python/NumPy, the bit-hack may not show speedup due to 
interpreter overhead. This benchmark demonstrates:
1. Operation count comparison
2. Theoretical cycle savings
3. Actual timing in vectorized NumPy operations
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import time
from typing import Callable, Tuple
from src import (
    float_to_int,
    int_to_float,
    newton_step_invsqrt
)


# The optimized magic constant
MAGIC_CONSTANT = 0x5f375966


def standard_invsqrt(x: np.ndarray) -> np.ndarray:
    """Standard library inverse square root: 1/sqrt(x)"""
    return 1.0 / np.sqrt(x)


def fast_invsqrt_1iter(x: np.ndarray) -> np.ndarray:
    """Fast inverse square root with 1 Newton iteration."""
    I_x = float_to_int(x)
    I_y = np.uint32(MAGIC_CONSTANT) - (I_x >> 1)
    y = int_to_float(I_y)
    return newton_step_invsqrt(y, x)


def fast_invsqrt_2iter(x: np.ndarray) -> np.ndarray:
    """Fast inverse square root with 2 Newton iterations."""
    I_x = float_to_int(x)
    I_y = np.uint32(MAGIC_CONSTANT) - (I_x >> 1)
    y = int_to_float(I_y)
    y = newton_step_invsqrt(y, x)
    return newton_step_invsqrt(y, x)


def benchmark(func: Callable, x: np.ndarray, n_trials: int = 100) -> Tuple[float, float]:
    """
    Benchmark a function over multiple trials.
    
    Returns:
        Tuple of (mean_time_ms, std_time_ms)
    """
    times = []
    
    # Warmup
    for _ in range(5):
        _ = func(x)
    
    # Timed trials
    for _ in range(n_trials):
        start = time.perf_counter()
        _ = func(x)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms
    
    return np.mean(times), np.std(times)


def count_operations():
    """
    Count theoretical arithmetic operations for each method.
    
    Standard: 1 sqrt + 1 div = 2 expensive ops
    Fast (1 iter): 1 shift + 1 sub + 3 mul + 1 sub = 1 shift + 2 sub + 3 mul
    Fast (2 iter): 1 shift + 1 sub + 6 mul + 2 sub = 1 shift + 3 sub + 6 mul
    """
    print("\n    Theoretical Operation Count (per element):")
    print("    " + "-" * 50)
    print("    Standard (1/sqrt(x)):")
    print("        - 1 square root")
    print("        - 1 division")
    print("        = 2 expensive FP operations")
    print()
    print("    Fast InvSqrt (1 Newton iteration):")
    print("        - 1 integer right shift")
    print("        - 1 integer subtraction")
    print("        - 3 multiplications")
    print("        - 1 subtraction")
    print("        = 1 shift + 4 mul/sub (cheap ops)")
    print()
    print("    Fast InvSqrt (2 Newton iterations):")
    print("        - 1 integer right shift")
    print("        - 1 integer subtraction")
    print("        - 6 multiplications")
    print("        - 2 subtractions")
    print("        = 1 shift + 8 mul/sub (cheap ops)")
    print()
    print("    Note: On 1990s hardware, sqrt and div were 10-50x slower than mul/add")


def main():
    print("=" * 70)
    print("Experiment 04: Performance Benchmark")
    print("=" * 70)
    
    # Generate test data
    n_elements = 1_000_000
    print(f"\n[1] Generating test data: {n_elements:,} random floats...")
    rng = np.random.default_rng(42)
    x = rng.uniform(0.001, 1000.0, n_elements).astype(np.float32)
    
    # Operation count analysis
    print("\n[2] Theoretical Operation Analysis...")
    count_operations()
    
    # Accuracy comparison
    print("\n[3] Accuracy Comparison...")
    y_standard = standard_invsqrt(x)
    y_fast_1 = fast_invsqrt_1iter(x)
    y_fast_2 = fast_invsqrt_2iter(x)
    
    error_1 = np.max(np.abs(y_fast_1 - y_standard) / np.abs(y_standard))
    error_2 = np.max(np.abs(y_fast_2 - y_standard) / np.abs(y_standard))
    
    print(f"    Fast InvSqrt (1 iter) max relative error: {error_1:.6e}")
    print(f"    Fast InvSqrt (2 iter) max relative error: {error_2:.6e}")
    
    # Performance benchmark
    print("\n[4] Performance Benchmark (NumPy vectorized, 100 trials)...")
    print("    " + "-" * 50)
    
    methods = [
        ("Standard (1/sqrt(x))", standard_invsqrt),
        ("Fast InvSqrt (1 iter)", fast_invsqrt_1iter),
        ("Fast InvSqrt (2 iter)", fast_invsqrt_2iter),
    ]
    
    results = []
    for name, func in methods:
        mean_ms, std_ms = benchmark(func, x, n_trials=100)
        results.append((name, mean_ms, std_ms))
        print(f"    {name:25s}: {mean_ms:8.3f} ± {std_ms:.3f} ms")
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    standard_time = results[0][1]
    fast_1_time = results[1][1]
    fast_2_time = results[2][1]
    
    print(f"\n    Speedup (1 iter vs standard): {standard_time/fast_1_time:.2f}x")
    print(f"    Speedup (2 iter vs standard): {standard_time/fast_2_time:.2f}x")
    
    print("\n    Note: In modern NumPy, sqrt is highly optimized with SIMD.")
    print("    The bit-hack's advantage was most significant on 1990s FPUs")
    print("    where sqrt/div were order(s) of magnitude slower than mul/add.")
    
    print("\n    Historical Context (approximate Pentium cycle counts):")
    print("    " + "-" * 50)
    print("    FDIV (float divide):    ~40 cycles")
    print("    FSQRT (float sqrt):     ~70 cycles")
    print("    FMUL (float multiply):  ~3 cycles")
    print("    FADD (float add):       ~3 cycles")
    print()
    print("    Standard (sqrt + div):  ~110 cycles")
    print("    Fast (1 iter):          ~15-20 cycles")
    print("    Theoretical speedup:    ~5-7x")
    
    # Memory bandwidth analysis
    print("\n[5] Throughput Analysis...")
    data_size_mb = x.nbytes / (1024 * 1024)
    throughput_standard = data_size_mb / (results[0][1] / 1000)  # MB/s
    throughput_fast_2 = data_size_mb / (results[2][1] / 1000)
    
    print(f"    Data size: {data_size_mb:.2f} MB")
    print(f"    Standard throughput: {throughput_standard:.1f} MB/s")
    print(f"    Fast (2 iter) throughput: {throughput_fast_2:.1f} MB/s")
    
    print("\n" + "=" * 70)
    print("Experiment Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
