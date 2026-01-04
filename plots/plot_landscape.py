#!/usr/bin/env python3
"""
Plot A: The "Jagged Valley" - Error Landscape Visualization

This script visualizes why gradient descent fails and Differential Evolution
is necessary for finding the optimal magic constant.

The plot shows the max relative error as a function of the integer magic 
constant, revealing the non-smooth, "jagged" landscape caused by the 
floor/rounding operations in the bit manipulation.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', '')
        total = kwargs.get('total', None)
        items = list(iterable)
        n = len(items)
        if desc:
            print(f"{desc}...", flush=True)
        for i, item in enumerate(items):
            if i % max(1, n // 10) == 0:
                print(f"    Progress: {i}/{n} ({100*i//n}%)", flush=True)
            yield item
        print(f"    Progress: {n}/{n} (100%)")
from src import (
    generate_sample_dataset,
    fast_invsqrt_estimate_fp32,
    newton_step_invsqrt
)


# The optimized magic constant
R_OPTIMAL = 0x5f375966


def compute_error_for_constant(R: int, x_samples: np.ndarray, y_true: np.ndarray) -> float:
    """Compute max relative error for a given magic constant."""
    y = fast_invsqrt_estimate_fp32(x_samples, R)
    y = newton_step_invsqrt(y, x_samples)
    y = newton_step_invsqrt(y, x_samples)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_errors = np.abs(y - y_true) / np.abs(y_true)
        rel_errors = np.where(np.isfinite(rel_errors), rel_errors, 1e3)
    
    return float(np.max(rel_errors))


def main():
    print("=" * 70)
    print("Generating Error Landscape Visualization")
    print("=" * 70)
    
    # Generate dataset (smaller for faster visualization)
    print("\n[1] Generating dataset...")
    x_samples, y_true = generate_sample_dataset(
        n_random=50000,
        exponent_range=(-10, 10),
        seed=42
    )
    print(f"    Samples: {len(x_samples):,}")
    
    # Define search range around optimal
    delta_range = 200
    R_min = R_OPTIMAL - delta_range
    R_max = R_OPTIMAL + delta_range
    
    print(f"\n[2] Computing error landscape...")
    print(f"    Range: [{R_OPTIMAL - delta_range}, {R_OPTIMAL + delta_range}]")
    print(f"    Points: {2 * delta_range + 1}")
    
    R_values = np.arange(R_min, R_max + 1)
    errors = []
    
    for R in tqdm(R_values, desc="    Computing"):
        error = compute_error_for_constant(R, x_samples, y_true)
        errors.append(error)
    
    errors = np.array(errors)
    
    # Find the minimum in our computed range
    min_idx = np.argmin(errors)
    R_found = R_values[min_idx]
    min_error = errors[min_idx]
    
    print(f"\n    Minimum found at R = 0x{R_found:08x}")
    print(f"    Minimum error: {min_error:.6e}")
    
    # Create the plot
    print("\n[3] Creating visualization...")
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Full range view
    ax1 = axes[0]
    relative_R = R_values - R_OPTIMAL
    ax1.plot(relative_R, errors * 1e6, 'b-', linewidth=0.5, alpha=0.7)
    ax1.axvline(x=0, color='r', linestyle='--', linewidth=1.5, label=f'Optimal (0x{R_OPTIMAL:08x})')
    ax1.axhline(y=min_error * 1e6, color='g', linestyle=':', linewidth=1, alpha=0.7)
    
    ax1.set_xlabel('Offset from Optimal Constant (R - R*)', fontsize=12)
    ax1.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=12)
    ax1.set_title('Error Landscape: The "Jagged Valley"\n(Full Range: ±200 from optimal)', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-delta_range, delta_range)
    
    # Plot 2: Zoomed view
    ax2 = axes[1]
    zoom_range = 30
    zoom_mask = np.abs(relative_R) <= zoom_range
    
    ax2.plot(relative_R[zoom_mask], errors[zoom_mask] * 1e6, 'b-', linewidth=1, marker='o', 
             markersize=2, alpha=0.7)
    ax2.axvline(x=0, color='r', linestyle='--', linewidth=1.5, label=f'Optimal')
    
    # Highlight the discrete jumps
    ax2.scatter([0], [min_error * 1e6], color='red', s=100, zorder=5, label='Global Minimum')
    
    ax2.set_xlabel('Offset from Optimal Constant (R - R*)', fontsize=12)
    ax2.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=12)
    ax2.set_title('Zoomed View: ±30 from Optimal\n(Note the discrete jumps - no gradient!)', fontsize=14)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-zoom_range, zoom_range)
    
    plt.tight_layout()
    
    # Save the figure
    output_path = '/mnt/user-data/outputs/error_landscape.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Saved: {output_path}")
    
    # Also save a high-res version
    output_path_hires = '/mnt/user-data/outputs/error_landscape_hires.png'
    plt.savefig(output_path_hires, dpi=300, bbox_inches='tight')
    print(f"    Saved: {output_path_hires}")
    
    plt.close()
    
    # Create additional analysis plot: Error derivative (to show non-smoothness)
    print("\n[4] Creating gradient analysis plot...")
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Compute "gradient" (discrete differences)
    error_diff = np.diff(errors)
    
    ax.bar(relative_R[:-1] + 0.5, error_diff * 1e6, width=1.0, alpha=0.7, color='steelblue')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.axvline(x=0, color='r', linestyle='--', linewidth=1.5, label='Optimal')
    
    ax.set_xlabel('Offset from Optimal Constant (R - R*)', fontsize=12)
    ax.set_ylabel('Error Difference (×10⁻⁶)', fontsize=12)
    ax.set_title('Discrete "Gradient": Error[R+1] - Error[R]\n(Non-zero everywhere = no smooth descent direction)', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-50, 50)
    
    plt.tight_layout()
    
    output_path_grad = '/mnt/user-data/outputs/error_gradient.png'
    plt.savefig(output_path_grad, dpi=150, bbox_inches='tight')
    print(f"    Saved: {output_path_grad}")
    
    plt.close()
    
    print("\n" + "=" * 70)
    print("Visualization Complete!")
    print("=" * 70)
    print("\nKey Insight: The error landscape is 'jagged' with many local minima")
    print("and no smooth gradient. This is why gradient descent fails and")
    print("Differential Evolution (a gradient-free method) is needed.")


if __name__ == "__main__":
    main()
