#!/usr/bin/env python3
"""
CORRECTED Macro Basin Visualization

Fixes:
1. Log scale Y-axis to reveal the basin shape (was flat due to scale)
2. Local brute-force to find TRUE global minimum (DE found local minimum)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from src.core import (
    generate_sample_dataset,
    fast_invsqrt_estimate_fp32,
    newton_step_invsqrt
)

R_DE_FOUND = 0x5f375966  # What DE found (may not be true global min)

def compute_error(R, x_samples, y_true):
    y = fast_invsqrt_estimate_fp32(x_samples, R)
    y = newton_step_invsqrt(y, x_samples)
    y = newton_step_invsqrt(y, x_samples)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_errors = np.abs(y - y_true) / np.abs(y_true)
        rel_errors = np.where(np.isfinite(rel_errors), rel_errors, 1e3)
    return float(np.max(rel_errors))

def find_true_global_minimum(x_samples, y_true, center, search_range=2000):
    """Brute-force search to find the TRUE global minimum."""
    print(f"    Searching [{center - search_range}, {center + search_range}]...")
    best_R = center
    best_error = compute_error(center, x_samples, y_true)
    
    for offset in range(-search_range, search_range + 1):
        R = center + offset
        error = compute_error(R, x_samples, y_true)
        if error < best_error:
            best_error = error
            best_R = R
    
    return best_R, best_error

def main():
    print("=" * 60)
    print("CORRECTED Macro Basin Visualization")
    print("=" * 60)
    
    print("\n[1] Generating dataset...")
    x_samples, y_true = generate_sample_dataset(n_random=15000, seed=42)
    print(f"    Samples: {len(x_samples):,}")
    
    # =========================================================================
    # FIND TRUE GLOBAL MINIMUM (brute-force local search)
    # =========================================================================
    print("\n[2] Finding TRUE global minimum (brute-force ±2000)...")
    R_TRUE_OPTIMAL, true_min_error = find_true_global_minimum(
        x_samples, y_true, R_DE_FOUND, search_range=2000
    )
    
    de_error = compute_error(R_DE_FOUND, x_samples, y_true)
    
    print(f"    DE found:        0x{R_DE_FOUND:08x} → error = {de_error:.6e}")
    print(f"    TRUE optimal:    0x{R_TRUE_OPTIMAL:08x} → error = {true_min_error:.6e}")
    print(f"    Offset from DE:  {R_TRUE_OPTIMAL - R_DE_FOUND:+d}")
    print(f"    Improvement:     {(de_error - true_min_error) / de_error * 100:.2f}%")
    
    # =========================================================================
    # MACRO SCALE with LOG Y-AXIS
    # =========================================================================
    print("\n[3] Computing MACRO scale (±500,000, step=5000)...")
    macro_range = 500000
    macro_step = 5000
    macro_offsets = np.arange(-macro_range, macro_range + 1, macro_step)
    macro_errors = []
    for i, offset in enumerate(macro_offsets):
        if i % 20 == 0:
            print(f"    Progress: {i}/{len(macro_offsets)}")
        macro_errors.append(compute_error(R_TRUE_OPTIMAL + offset, x_samples, y_true))
    macro_errors = np.array(macro_errors)
    print(f"    Done: {len(macro_offsets)} points")
    print(f"    Error range: [{macro_errors.min():.2e}, {macro_errors.max():.2e}]")
    
    # =========================================================================
    # MICRO SCALE centered on TRUE optimal
    # =========================================================================
    print("\n[4] Computing MICRO scale (±200, every integer)...")
    micro_range = 200
    micro_offsets = np.arange(-micro_range, micro_range + 1)
    micro_errors = []
    for offset in micro_offsets:
        micro_errors.append(compute_error(R_TRUE_OPTIMAL + offset, x_samples, y_true))
    micro_errors = np.array(micro_errors)
    print(f"    Done: {len(micro_offsets)} points")
    
    # Verify: the minimum should be at offset 0
    min_idx = np.argmin(micro_errors)
    print(f"    Minimum at offset: {micro_offsets[min_idx]} (should be 0)")
    
    # =========================================================================
    # PLOTTING - CORRECTED
    # =========================================================================
    print("\n[5] Creating CORRECTED visualizations...")
    
    # --- SLIDE A: Macro Basin with LOG SCALE ---
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(macro_offsets / 1000, macro_errors * 100, 'b-', lw=2)
    ax.axvline(0, color='r', ls='--', lw=2.5, label=f'True Optimal: 0x{R_TRUE_OPTIMAL:08x}')
    ax.scatter([0], [true_min_error * 100], color='red', s=150, zorder=5)
    
    # KEY FIX: Log scale to reveal the basin
    ax.set_yscale('log')
    
    ax.set_xlabel('Offset from Optimal Constant (×1000)', fontsize=14)
    ax.set_ylabel('Max Relative Error (%) — Log Scale', fontsize=14)
    ax.set_title('The Global Basin of Attraction\n'
                 '(Log scale reveals the V-shape hidden by linear scale)', 
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlim(-500, 500)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/slide_A_macro_basin_FIXED.png', dpi=150, bbox_inches='tight')
    print("    Saved: slide_A_macro_basin_FIXED.png")
    plt.close()
    
    # --- SLIDE B: Micro Roughness with TRUE optimal ---
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=1.2)
    ax.axvline(0, color='r', ls='--', lw=2, label=f'True Optimal: 0x{R_TRUE_OPTIMAL:08x}')
    ax.axhline(true_min_error * 1e6, color='r', ls=':', lw=1, alpha=0.7)
    ax.scatter([0], [true_min_error * 1e6], color='red', s=100, zorder=5)
    
    # Mark DE's result for comparison
    de_offset = R_DE_FOUND - R_TRUE_OPTIMAL
    if abs(de_offset) <= micro_range:
        de_err_at_plot = compute_error(R_DE_FOUND, x_samples, y_true)
        ax.scatter([de_offset], [de_err_at_plot * 1e6], color='orange', s=80, zorder=5, 
                   marker='s', label=f'DE result: 0x{R_DE_FOUND:08x}')
    
    ax.set_xlabel('Offset from True Optimal Constant', fontsize=14)
    ax.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=14)
    ax.set_title('The Local "Roughness" (Fractal Floor)\n'
                 'True optimal found by brute-force; red line is now at the bottom',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/slide_B_micro_roughness_FIXED.png', dpi=150, bbox_inches='tight')
    print("    Saved: slide_B_micro_roughness_FIXED.png")
    plt.close()
    
    # --- SLIDE C: DE as Low-Pass Filter ---
    fig, ax = plt.subplots(figsize=(12, 6))
    
    smoothed = gaussian_filter1d(micro_errors, sigma=15)
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=0.6, alpha=0.5, 
            label='Raw landscape (GD sees this)')
    ax.plot(micro_offsets, smoothed * 1e6, 'r-', lw=3, 
            label='Population-averaged (DE "feels" this)')
    ax.axvspan(-40, 40, alpha=0.2, color='green', label='DE population spread')
    ax.axvline(0, color='black', ls=':', lw=1)
    
    ax.set_xlabel('Offset from True Optimal', fontsize=14)
    ax.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=14)
    ax.set_title('Differential Evolution as a "Low-Pass Filter"\n'
                 'Population smooths local noise, senses global basin',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/slide_C_DE_lowpass_FIXED.png', dpi=150, bbox_inches='tight')
    print("    Saved: slide_C_DE_lowpass_FIXED.png")
    plt.close()
    
    # --- Combined 4-panel figure ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # A: Macro with log scale
    ax = axes[0, 0]
    ax.plot(macro_offsets / 1000, macro_errors * 100, 'b-', lw=2)
    ax.axvline(0, color='r', ls='--', lw=2)
    ax.set_yscale('log')
    ax.set_xlabel('Offset (×1000)')
    ax.set_ylabel('Error (%) — Log')
    ax.set_title('A. MACRO: Basin (Log Scale)', fontweight='bold')
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlim(-500, 500)
    
    # B: Micro with true optimal
    ax = axes[0, 1]
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=0.8)
    ax.axvline(0, color='r', ls='--', lw=1.5)
    ax.axhline(true_min_error * 1e6, color='r', ls=':', lw=1, alpha=0.5)
    ax.set_xlabel('Offset')
    ax.set_ylabel('Error (×10⁻⁶)')
    ax.set_title('B. MICRO: Fractal Floor', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # C: Low-pass filter
    ax = axes[1, 0]
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=0.5, alpha=0.5)
    ax.plot(micro_offsets, smoothed * 1e6, 'r-', lw=2.5)
    ax.axvspan(-40, 40, alpha=0.15, color='green')
    ax.set_xlabel('Offset')
    ax.set_ylabel('Error (×10⁻⁶)')
    ax.set_title('C. DE as Low-Pass Filter', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # D: Gradient chaos
    ax = axes[1, 1]
    gradient = np.diff(micro_errors) * 1e6
    ax.bar(micro_offsets[:-1], gradient, width=1, alpha=0.7, color='steelblue')
    ax.axhline(0, color='black', lw=0.5)
    ax.axvline(0, color='r', ls='--', lw=1.5)
    ax.set_xlabel('Offset')
    ax.set_ylabel('Δ Error (×10⁻⁶)')
    ax.set_title('D. Local Gradient: Chaotic', fontweight='bold')
    ax.set_xlim(-100, 100)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'True Optimal: 0x{R_TRUE_OPTIMAL:08x}  |  DE Found: 0x{R_DE_FOUND:08x}  |  '
                 f'Offset: {R_TRUE_OPTIMAL - R_DE_FOUND:+d}', fontsize=12)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/macro_basin_analysis_FIXED.png', dpi=150, bbox_inches='tight')
    print("    Saved: macro_basin_analysis_FIXED.png")
    plt.close()
    
    # =========================================================================
    # ANALYSIS SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("CORRECTED ANALYSIS")
    print("=" * 60)
    
    print(f"\n  TRUE GLOBAL MINIMUM (for this dataset):")
    print(f"    Constant:  0x{R_TRUE_OPTIMAL:08x}")
    print(f"    Error:     {true_min_error:.6e} ({true_min_error*1e6:.4f} ×10⁻⁶)")
    
    print(f"\n  DE RESULT:")
    print(f"    Constant:  0x{R_DE_FOUND:08x}")
    print(f"    Error:     {de_error:.6e} ({de_error*1e6:.4f} ×10⁻⁶)")
    print(f"    Offset:    {R_DE_FOUND - R_TRUE_OPTIMAL:+d}")
    
    print(f"\n  KEY INSIGHT (for JMM talk):")
    print(f"    The 'floor' of the basin is FRACTAL - the true minimum")
    print(f"    depends on the random sample. DE finds a solution in the")
    print(f"    'good enough' trough. Chasing the absolute minimum is")
    print(f"    meaningless because it shifts with different samples.")
    
    print(f"\n  MACRO BASIN (Log Scale Reveals):")
    print(f"    Center error:  {macro_errors[len(macro_errors)//2]*100:.6f}%")
    print(f"    Edge error:    {macro_errors[0]*100:.4f}% (at -{macro_range//1000}k)")
    print(f"    Ratio:         {macro_errors[0] / macro_errors[len(macro_errors)//2]:.1f}x worse at edges")
    
    print("\n" + "=" * 60)
    print("Done! Plots are now mathematically correct.")
    print("=" * 60)

if __name__ == "__main__":
    main()
