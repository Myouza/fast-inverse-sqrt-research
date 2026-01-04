#!/usr/bin/env python3
"""
Macro Basin Visualization: Global Convexity with Local Roughness

Shows WHY Differential Evolution works:
1. MACRO: Global "Basin of Attraction" - quasi-convex
2. MICRO: Local "roughness" from bit-level discretization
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

R_OPTIMAL = 0x5f375966

def compute_error(R, x_samples, y_true):
    y = fast_invsqrt_estimate_fp32(x_samples, R)
    y = newton_step_invsqrt(y, x_samples)
    y = newton_step_invsqrt(y, x_samples)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_errors = np.abs(y - y_true) / np.abs(y_true)
        rel_errors = np.where(np.isfinite(rel_errors), rel_errors, 1e3)
    return float(np.max(rel_errors))

def main():
    print("=" * 60)
    print("Generating Macro Basin Visualization")
    print("=" * 60)
    
    print("\n[1] Generating dataset...")
    x_samples, y_true = generate_sample_dataset(n_random=15000, seed=42)
    print(f"    Samples: {len(x_samples):,}")
    
    # MACRO SCALE
    print("\n[2] Computing MACRO scale (±50,000, step=500)...")
    macro_range = 50000
    macro_step = 500
    macro_offsets = np.arange(-macro_range, macro_range + 1, macro_step)
    macro_errors = []
    for i, offset in enumerate(macro_offsets):
        if i % 20 == 0:
            print(f"    Progress: {i}/{len(macro_offsets)}")
        macro_errors.append(compute_error(R_OPTIMAL + offset, x_samples, y_true))
    macro_errors = np.clip(np.array(macro_errors), 0, 1.0)
    print(f"    Done: {len(macro_offsets)} points")
    
    # MICRO SCALE
    print("\n[3] Computing MICRO scale (±150, every integer)...")
    micro_range = 150
    micro_offsets = np.arange(-micro_range, micro_range + 1)
    micro_errors = []
    for offset in micro_offsets:
        micro_errors.append(compute_error(R_OPTIMAL + offset, x_samples, y_true))
    micro_errors = np.array(micro_errors)
    print(f"    Done: {len(micro_offsets)} points")
    
    # PLOTTING
    print("\n[4] Creating visualizations...")
    
    # Main combined figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Panel A: Macro Basin
    ax = axes[0, 0]
    ax.plot(macro_offsets / 1000, macro_errors * 100, 'b-', lw=2)
    ax.axvline(0, color='r', ls='--', lw=2, label='Optimal R*')
    ax.fill_between(macro_offsets / 1000, 0, macro_errors * 100, alpha=0.2)
    ax.set_xlabel('Offset from Optimal (×1000)')
    ax.set_ylabel('Max Relative Error (%)')
    ax.set_title('A. MACRO: Global Basin of Attraction', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-50, 50)
    ax.set_ylim(0, 100)
    
    # Panel B: Micro Roughness
    ax = axes[0, 1]
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=0.8)
    ax.axvline(0, color='r', ls='--', lw=1.5, label='Optimal R*')
    ax.set_xlabel('Offset from Optimal')
    ax.set_ylabel('Max Relative Error (×10⁻⁶)')
    ax.set_title('B. MICRO: Local Roughness ("Teeth")', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Panel C: DE Low-Pass Filter
    ax = axes[1, 0]
    smoothed = gaussian_filter1d(micro_errors, sigma=15)
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=0.5, alpha=0.5, label='Raw (GD sees this)')
    ax.plot(micro_offsets, smoothed * 1e6, 'r-', lw=2.5, label='Smoothed (DE "feels" this)')
    ax.axvspan(-40, 40, alpha=0.15, color='green', label='DE population spread')
    ax.set_xlabel('Offset from Optimal')
    ax.set_ylabel('Max Relative Error (×10⁻⁶)')
    ax.set_title('C. DE as "Low-Pass Filter"', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Panel D: Discrete gradient (why GD fails)
    ax = axes[1, 1]
    gradient = np.diff(micro_errors) * 1e6
    ax.bar(micro_offsets[:-1], gradient, width=1, alpha=0.7, color='steelblue')
    ax.axhline(0, color='black', lw=0.5)
    ax.axvline(0, color='r', ls='--', lw=1.5)
    ax.set_xlabel('Offset from Optimal')
    ax.set_ylabel('Δ Error (×10⁻⁶)')
    ax.set_title('D. Local "Gradient": Chaotic!', fontweight='bold')
    ax.set_xlim(-50, 50)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/macro_basin_analysis.png', dpi=150, bbox_inches='tight')
    print("    Saved: macro_basin_analysis.png")
    plt.close()
    
    # Individual slides
    # Slide A
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(macro_offsets / 1000, macro_errors * 100, 'b-', lw=2.5)
    ax.axvline(0, color='r', ls='--', lw=3, label='Optimal 0x5f375966')
    ax.fill_between(macro_offsets / 1000, 0, macro_errors * 100, alpha=0.25, color='blue')
    ax.scatter([0], [macro_errors[len(macro_errors)//2]*100], color='red', s=200, zorder=5)
    ax.set_xlabel('Offset from Optimal Constant (×1000)', fontsize=14)
    ax.set_ylabel('Max Relative Error (%)', fontsize=14)
    ax.set_title('The Global Basin of Attraction\nWhy trial-and-error could find it', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-50, 50)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/slide_A_macro_basin.png', dpi=150, bbox_inches='tight')
    print("    Saved: slide_A_macro_basin.png")
    plt.close()
    
    # Slide B
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=1.2)
    ax.axvline(0, color='r', ls='--', lw=2, label='Optimal')
    ax.set_xlabel('Offset from Optimal Constant', fontsize=14)
    ax.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=14)
    ax.set_title('Zoomed In: The Local Roughness\nGradient Descent gets trapped in these "teeth"', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/slide_B_micro_roughness.png', dpi=150, bbox_inches='tight')
    print("    Saved: slide_B_micro_roughness.png")
    plt.close()
    
    # Slide C
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(micro_offsets, micro_errors * 1e6, 'b-', lw=0.6, alpha=0.5, label='Raw landscape (GD view)')
    ax.plot(micro_offsets, smoothed * 1e6, 'r-', lw=3, label='Population-averaged (DE view)')
    ax.axvspan(-40, 40, alpha=0.2, color='green', label='DE population spread')
    ax.set_xlabel('Offset from Optimal Constant', fontsize=14)
    ax.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=14)
    ax.set_title('Differential Evolution as a "Low-Pass Filter"\nPopulation smooths local noise, senses global basin', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/slide_C_DE_lowpass.png', dpi=150, bbox_inches='tight')
    print("    Saved: slide_C_DE_lowpass.png")
    plt.close()
    
    # Analysis
    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    print(f"\n  MACRO SCALE (Basin):")
    print(f"    Range: ±{macro_range:,}")
    print(f"    Min error at center: {macro_errors[len(macro_errors)//2]*100:.4f}%")
    print(f"    Error at edges: {macro_errors[0]*100:.1f}%, {macro_errors[-1]*100:.1f}%")
    print(f"\n  MICRO SCALE (Roughness):")
    print(f"    Range: ±{micro_range}")
    print(f"    Error variance: {np.std(micro_errors)*1e6:.2f} ×10⁻⁶")
    print(f"    Local minima: ~{np.sum(np.diff(np.sign(np.diff(micro_errors))) > 0)}")
    print(f"\n  WHY DE WORKS:")
    print(f"    • Population spans wide area → sees global basin")
    print(f"    • Mutations hop over local teeth")
    print(f"    • Selection follows macro gradient")
    print(f"\n  WHY GD FAILS:")
    print(f"    • Local gradient is chaotic (see Panel D)")
    print(f"    • No consistent descent direction")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)

if __name__ == "__main__":
    main()
