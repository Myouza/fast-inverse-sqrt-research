#!/usr/bin/env python3
"""
Plot Chebyshev Comparison: Strategic vs Greedy Optimization

This script generates visualizations comparing the DE-optimized constant
against the theoretically optimal Chebyshev constant, demonstrating:

1. Initial error profiles (where Chebyshev wins)
2. Post-Newton error profiles (where DE wins)
3. The "Strategic vs Greedy" trade-off

These figures correspond to slides 21 and 23 in the JMM presentation.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

from src.bit_manipulation import float_to_int, int_to_float
from src.objectives import fast_invsqrt_estimate_fp32, newton_step_invsqrt
from src.theoretical import compute_chebyshev_constant_fp32, compute_chebyshev_sigma


# Constants for comparison
R_DE = 0x5f375966          # DE-optimized constant
R_QUAKE = 0x5f3759df       # Original Quake III constant
R_CHEBY = compute_chebyshev_constant_fp32()  # Chebyshev-derived constant (0x5F37BCB6)

# Output directory
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_samples(n_samples=1000000):
    """Generate evaluation samples in [1, 4] range."""
    x_samples = np.linspace(1.0, 4.0, n_samples, dtype=np.float32)
    y_true = (1.0 / np.sqrt(x_samples)).astype(np.float32)
    return x_samples, y_true


def compute_error_profiles(x_samples, y_true, R):
    """Compute relative error at each stage for a given constant."""
    y0 = fast_invsqrt_estimate_fp32(x_samples, R)
    y1 = newton_step_invsqrt(y0, x_samples)
    y2 = newton_step_invsqrt(y1, x_samples)
    
    err0 = np.abs((y0 - y_true) / y_true)
    err1 = np.abs((y1 - y_true) / y_true)
    err2 = np.abs((y2 - y_true) / y_true)
    
    return err0, err1, err2


def plot_initial_error_comparison(x_samples, y_true, save=True):
    """
    Plot initial approximation error (y₀) for both constants.
    
    This shows that Chebyshev wins at the initial step.
    """
    err0_de, _, _ = compute_error_profiles(x_samples, y_true, R_DE)
    err0_cheby, _, _ = compute_error_profiles(x_samples, y_true, R_CHEBY)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Subsample for plotting (too many points slows rendering)
    step = max(1, len(x_samples) // 10000)
    
    ax.plot(x_samples[::step], err0_de[::step], 
            label=f'DE (0x{R_DE:08X})', alpha=0.7, linewidth=1, color='green')
    ax.plot(x_samples[::step], err0_cheby[::step], 
            label=f'Chebyshev (0x{R_CHEBY:08X})', alpha=0.7, linewidth=1, 
            linestyle='--', color='red')
    
    ax.set_xlabel('Input x', fontsize=12)
    ax.set_ylabel('Relative Error', fontsize=12)
    ax.set_title('Initial Approximation Error (y₀) — Before Newton Iteration\n'
                 '"Greedy" Chebyshev wins this stage', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add max error annotations
    max_de = np.max(err0_de)
    max_cheby = np.max(err0_cheby)
    ax.text(0.02, 0.98, f'Max Error:\n  DE: {max_de:.4f} ({max_de*100:.2f}%)\n  Cheby: {max_cheby:.4f} ({max_cheby*100:.2f}%)',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save:
        ensure_output_dir()
        plt.savefig(os.path.join(OUTPUT_DIR, 'chebyshev_initial_error.png'), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(OUTPUT_DIR, 'chebyshev_initial_error.pdf'), bbox_inches='tight')
        print(f"Saved: chebyshev_initial_error.png/pdf")
    
    return fig, ax


def plot_newton1_error_comparison(x_samples, y_true, save=True):
    """
    Plot error after 1 Newton iteration (y₁) for both constants.
    
    This is the "DE Win" figure — DE beats Chebyshev where it matters.
    """
    _, err1_de, _ = compute_error_profiles(x_samples, y_true, R_DE)
    _, err1_cheby, _ = compute_error_profiles(x_samples, y_true, R_CHEBY)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    step = max(1, len(x_samples) // 10000)
    
    ax.plot(x_samples[::step], err1_de[::step], 
            label=f'DE (0x{R_DE:08X})', alpha=0.9, linewidth=1.5, color='green')
    ax.plot(x_samples[::step], err1_cheby[::step], 
            label=f'Chebyshev (0x{R_CHEBY:08X})', alpha=0.7, linewidth=1.5, 
            linestyle='--', color='red')
    
    ax.set_xlabel('Input x', fontsize=12)
    ax.set_ylabel('Relative Error', fontsize=12)
    ax.set_title('Error After 1 Newton Iteration (y₁) — The "DE Win"\n'
                 '"Strategic" DE beats "Greedy" Chebyshev at the finish line', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add max error annotations
    max_de = np.max(err1_de)
    max_cheby = np.max(err1_cheby)
    improvement = (max_cheby - max_de) / max_cheby * 100
    
    ax.text(0.02, 0.98, 
            f'Max Error:\n  DE: {max_de:.6f} ({max_de*100:.4f}%)\n  Cheby: {max_cheby:.6f} ({max_cheby*100:.4f}%)\n\n'
            f'DE improvement: {improvement:.1f}%',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    if save:
        ensure_output_dir()
        plt.savefig(os.path.join(OUTPUT_DIR, 'chebyshev_newton1_error.png'), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(OUTPUT_DIR, 'chebyshev_newton1_error.pdf'), bbox_inches='tight')
        print(f"Saved: chebyshev_newton1_error.png/pdf")
    
    return fig, ax


def plot_strategic_vs_greedy(x_samples, y_true, save=True):
    """
    Create a side-by-side comparison showing the strategic trade-off.
    """
    err0_de, err1_de, _ = compute_error_profiles(x_samples, y_true, R_DE)
    err0_cheby, err1_cheby, _ = compute_error_profiles(x_samples, y_true, R_CHEBY)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    step = max(1, len(x_samples) // 5000)
    
    # Left: Initial error (Chebyshev wins)
    ax = axes[0]
    ax.plot(x_samples[::step], err0_de[::step], 
            label='DE', alpha=0.8, linewidth=1, color='green')
    ax.plot(x_samples[::step], err0_cheby[::step], 
            label='Chebyshev', alpha=0.8, linewidth=1, linestyle='--', color='red')
    ax.set_xlabel('Input x', fontsize=11)
    ax.set_ylabel('Relative Error', fontsize=11)
    ax.set_title('Initial Step (y₀)\n"Greedy" Chebyshev Wins', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    max_de = np.max(err0_de)
    max_cheby = np.max(err0_cheby)
    winner = "Chebyshev" if max_cheby < max_de else "DE"
    ax.text(0.5, 0.02, f'Winner: {winner}\nMax: {min(max_de, max_cheby):.4f}', 
            transform=ax.transAxes, fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # Right: After Newton (DE wins)
    ax = axes[1]
    ax.plot(x_samples[::step], err1_de[::step], 
            label='DE', alpha=0.9, linewidth=1.5, color='green')
    ax.plot(x_samples[::step], err1_cheby[::step], 
            label='Chebyshev', alpha=0.7, linewidth=1.5, linestyle='--', color='red')
    ax.set_xlabel('Input x', fontsize=11)
    ax.set_ylabel('Relative Error', fontsize=11)
    ax.set_title('After 1 Newton (y₁)\n"Strategic" DE Wins', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    max_de = np.max(err1_de)
    max_cheby = np.max(err1_cheby)
    winner = "DE" if max_de < max_cheby else "Chebyshev"
    ax.text(0.5, 0.02, f'Winner: {winner}\nMax: {min(max_de, max_cheby):.6f}', 
            transform=ax.transAxes, fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.suptitle('Strategic vs Greedy Optimization Trade-off', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save:
        ensure_output_dir()
        plt.savefig(os.path.join(OUTPUT_DIR, 'strategic_vs_greedy.png'), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(OUTPUT_DIR, 'strategic_vs_greedy.pdf'), bbox_inches='tight')
        print(f"Saved: strategic_vs_greedy.png/pdf")
    
    return fig, axes


def plot_error_bar_comparison(x_samples, y_true, save=True):
    """
    Create a bar chart comparing max errors at each stage.
    """
    err0_de, err1_de, err2_de = compute_error_profiles(x_samples, y_true, R_DE)
    err0_cheby, err1_cheby, err2_cheby = compute_error_profiles(x_samples, y_true, R_CHEBY)
    
    stages = ['Initial (y₀)', 'After 1 Newton (y₁)', 'After 2 Newton (y₂)']
    de_errors = [np.max(err0_de), np.max(err1_de), np.max(err2_de)]
    cheby_errors = [np.max(err0_cheby), np.max(err1_cheby), np.max(err2_cheby)]
    
    x = np.arange(len(stages))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, de_errors, width, label=f'DE (0x{R_DE:08X})', color='green', alpha=0.8)
    bars2 = ax.bar(x + width/2, cheby_errors, width, label=f'Chebyshev (0x{R_CHEBY:08X})', color='red', alpha=0.8)
    
    ax.set_ylabel('Max Relative Error', fontsize=12)
    ax.set_title('Error Comparison: DE vs Chebyshev at Each Stage', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_yscale('log')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars, errors in [(bars1, de_errors), (bars2, cheby_errors)]:
        for bar, err in zip(bars, errors):
            height = bar.get_height()
            ax.annotate(f'{err:.2e}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8, rotation=45)
    
    # Mark winners
    for i, (de_e, ch_e) in enumerate(zip(de_errors, cheby_errors)):
        winner_x = x[i] - width/2 if de_e < ch_e else x[i] + width/2
        ax.annotate('★', xy=(winner_x, min(de_e, ch_e)), fontsize=14, ha='center', 
                    color='gold', fontweight='bold')
    
    plt.tight_layout()
    
    if save:
        ensure_output_dir()
        plt.savefig(os.path.join(OUTPUT_DIR, 'error_bar_comparison.png'), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(OUTPUT_DIR, 'error_bar_comparison.pdf'), bbox_inches='tight')
        print(f"Saved: error_bar_comparison.png/pdf")
    
    return fig, ax


def plot_linearization_approximation(save=True):
    """
    Plot the log₂(1+m) ≈ m + σ linearization and its error.
    """
    m = np.linspace(0, 1, 1000)
    log_exact = np.log2(1 + m)
    
    sigma = compute_chebyshev_sigma()
    log_approx = m + sigma
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: The approximation
    ax = axes[0]
    ax.plot(m, log_exact, label=r'$\log_2(1+m)$', linewidth=2, color='blue')
    ax.plot(m, log_approx, label=fr'$m + \sigma$ ($\sigma={sigma:.4f}$)', 
            linewidth=2, linestyle='--', color='red')
    ax.set_xlabel('Mantissa m', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Linearization Approximation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Right: The error
    ax = axes[1]
    error = log_exact - log_approx
    ax.plot(m, error, linewidth=2, color='purple')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Mark the equioscillation points
    m_star = 1.0 / np.log(2) - 1.0
    ax.axvline(x=m_star, color='green', linestyle=':', alpha=0.7, label=f'm* = {m_star:.4f}')
    ax.axvline(x=0, color='orange', linestyle=':', alpha=0.7)
    ax.axvline(x=1, color='orange', linestyle=':', alpha=0.7)
    
    max_err = np.max(np.abs(error))
    ax.axhline(y=max_err, color='red', linestyle='--', alpha=0.5, label=f'Max error = {max_err:.4f}')
    ax.axhline(y=-max_err, color='red', linestyle='--', alpha=0.5)
    
    ax.set_xlabel('Mantissa m', fontsize=12)
    ax.set_ylabel('Error', fontsize=12)
    ax.set_title('Linearization Error (Chebyshev Equioscillation)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        ensure_output_dir()
        plt.savefig(os.path.join(OUTPUT_DIR, 'linearization_approximation.png'), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(OUTPUT_DIR, 'linearization_approximation.pdf'), bbox_inches='tight')
        print(f"Saved: linearization_approximation.png/pdf")
    
    return fig, axes


def main():
    print("=" * 60)
    print("Generating Chebyshev Comparison Figures")
    print("=" * 60)
    
    print(f"\nConstants being compared:")
    print(f"  DE Optimal:  0x{R_DE:08X}")
    print(f"  Chebyshev:   0x{R_CHEBY:08X}")
    print(f"  Difference:  {R_CHEBY - R_DE:+d}")
    
    print("\n[1] Generating samples...")
    x_samples, y_true = generate_samples(n_samples=100000)
    print(f"    {len(x_samples):,} samples in [1.0, 4.0]")
    
    print("\n[2] Plotting linearization approximation...")
    plot_linearization_approximation()
    
    print("\n[3] Plotting initial error comparison...")
    plot_initial_error_comparison(x_samples, y_true)
    
    print("\n[4] Plotting post-Newton error comparison (The 'DE Win')...")
    plot_newton1_error_comparison(x_samples, y_true)
    
    print("\n[5] Plotting strategic vs greedy side-by-side...")
    plot_strategic_vs_greedy(x_samples, y_true)
    
    print("\n[6] Plotting error bar comparison...")
    plot_error_bar_comparison(x_samples, y_true)
    
    print("\n" + "=" * 60)
    print(f"All figures saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
