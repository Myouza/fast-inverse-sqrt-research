#!/usr/bin/env python3
"""
Plot B: The "Fixed-Point Log" Insight

This script visualizes the mathematical isomorphism between floating-point 
bit patterns and fixed-point logarithms - the key insight behind why the
bit manipulation trick works.

The plot shows:
1. True log₂(1 + m) vs the linear approximation m + σ
2. The error between them
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt


def main():
    print("=" * 70)
    print("Generating Log Linearization Visualization")
    print("=" * 70)
    
    # Mantissa range: m ∈ [0, 1)
    m = np.linspace(0, 1 - 1e-6, 1000)
    
    # True logarithm: log₂(1 + m)
    true_log = np.log2(1 + m)
    
    # The optimal sigma (empirically determined for minimum max error)
    sigma = 0.0450466
    
    # Linear approximation: m + σ
    linear_approx = m + sigma
    
    # Error
    error = true_log - linear_approx
    
    # Also show alternative sigma values
    sigma_values = {
        'σ = 0 (naive)': 0.0,
        'σ = 0.0430 (Quake III)': 0.0430,
        'σ = 0.0450466 (optimal)': 0.0450466,
        'σ = 0.0573 (log midpoint)': 0.0573,
    }
    
    print("\n[1] Computing log linearization...")
    print(f"    Mantissa range: [0, 1)")
    print(f"    Optimal sigma: {sigma}")
    
    # Create the visualization
    print("\n[2] Creating plots...")
    
    fig = plt.figure(figsize=(14, 10))
    
    # Plot 1: Log curves comparison
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(m, true_log, 'b-', linewidth=2, label='True: log₂(1+m)')
    ax1.plot(m, linear_approx, 'r--', linewidth=2, label=f'Linear: m + {sigma}')
    ax1.fill_between(m, true_log, linear_approx, alpha=0.2, color='purple')
    
    ax1.set_xlabel('Mantissa (m)', fontsize=12)
    ax1.set_ylabel('log₂(1+m)', fontsize=12)
    ax1.set_title('Logarithm vs Linear Approximation', fontsize=14)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.1)
    
    # Plot 2: Error for optimal sigma
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(m, error * 100, 'purple', linewidth=2)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.fill_between(m, error * 100, alpha=0.3, color='purple')
    
    max_error = np.max(np.abs(error))
    ax2.axhline(y=max_error * 100, color='r', linestyle='--', alpha=0.5, 
                label=f'Max |error| = {max_error:.4f}')
    ax2.axhline(y=-max_error * 100, color='r', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Mantissa (m)', fontsize=12)
    ax2.set_ylabel('Error (%)', fontsize=12)
    ax2.set_title(f'Approximation Error: log₂(1+m) - (m + σ)\nσ = {sigma}', fontsize=14)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 1)
    
    # Plot 3: Error comparison for different sigma values
    ax3 = fig.add_subplot(2, 2, 3)
    
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(sigma_values)))
    for (label, sig), color in zip(sigma_values.items(), colors):
        err = true_log - (m + sig)
        ax3.plot(m, err * 100, linewidth=1.5, label=f'{label}', color=color)
    
    ax3.axhline(y=0, color='black', linewidth=0.5)
    ax3.set_xlabel('Mantissa (m)', fontsize=12)
    ax3.set_ylabel('Error (%)', fontsize=12)
    ax3.set_title('Effect of σ on Approximation Error', fontsize=14)
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 1)
    
    # Plot 4: IEEE 754 bit interpretation visualization
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Show how float bits encode approximate log
    exponents = np.arange(-5, 6)
    mantissas = np.array([0.0, 0.25, 0.5, 0.75])
    
    for exp in exponents:
        for mant in mantissas:
            x = (1 + mant) * (2.0 ** exp)  # Use float power
            if x > 0:
                # Integer interpretation: (e + m) * 2^23
                # Approximately equals 2^23 * log2(x) + constant
                I_x = np.float32(x).view(np.uint32)
                approx_log = I_x / (2**23) - 127
                true_log_x = np.log2(x)
                
                ax4.scatter(true_log_x, approx_log, c='blue', s=20, alpha=0.6)
    
    # Perfect line
    log_range = np.linspace(-5, 6, 100)
    ax4.plot(log_range, log_range, 'r-', linewidth=2, label='Perfect: approx = true')
    ax4.plot(log_range, log_range + sigma, 'g--', linewidth=1.5, 
             label=f'With σ offset: approx = true + {sigma}', alpha=0.7)
    
    ax4.set_xlabel('True log₂(x)', fontsize=12)
    ax4.set_ylabel('Bit Pattern / 2²³ - 127', fontsize=12)
    ax4.set_title('IEEE 754 Bits ≈ Fixed-Point Logarithm', fontsize=14)
    ax4.legend(loc='lower right')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(-6, 7)
    ax4.set_ylim(-6, 7)
    ax4.set_aspect('equal')
    
    plt.tight_layout()
    
    # Save
    output_path = '/mnt/user-data/outputs/log_linearization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"    Saved: {output_path}")
    
    output_path_hires = '/mnt/user-data/outputs/log_linearization_hires.png'
    plt.savefig(output_path_hires, dpi=300, bbox_inches='tight')
    print(f"    Saved: {output_path_hires}")
    
    plt.close()
    
    # Create summary statistics
    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)
    
    print("\n    The Fast Inverse Square Root works because:")
    print("    1. IEEE 754 float bits encode an approximate logarithm")
    print("    2. For x = 2^e × (1+m), the integer bits ≈ 2²³ × (e + m + 127)")
    print("    3. This means: bits ≈ 2²³ × (log₂(x) + σ + 127)")
    print()
    print("    Therefore:")
    print("    • Bit-shift right by 1 ≈ divide log by 2")
    print("    • Subtracting from magic constant ≈ negating and adjusting")
    print("    • Result: bits of y₀ ≈ bits of 1/√x")
    print()
    print(f"    Max linearization error with σ = {sigma}: {max_error:.4f} ({max_error*100:.2f}%)")
    
    # Error comparison table
    print("\n    Sigma Value Comparison:")
    print("    " + "-" * 45)
    for label, sig in sigma_values.items():
        err = true_log - (m + sig)
        max_err = np.max(np.abs(err))
        print(f"    {label:30s}: max |error| = {max_err:.4f}")
    
    print("\n" + "=" * 70)
    print("Visualization Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
