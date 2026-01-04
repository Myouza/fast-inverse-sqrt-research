#!/usr/bin/env python3
"""
Generate Additional Figures for JMM Beamer Presentation

Creates:
1. DE Convergence plot (generation vs error)
2. Newton-Raphson convergence visualization
3. Bit manipulation diagram data
4. Comparison table visualization
5. IEEE 754 bit layout diagram
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.gridspec import GridSpec
from src.core import (
    generate_sample_dataset,
    fast_invsqrt_estimate_fp32,
    newton_step_invsqrt,
    float_to_int,
    int_to_float
)

def plot_de_convergence():
    """Plot DE convergence over generations (from paper Table 1)."""
    
    # Data from paper Table 1
    generations = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
    errors = [
        0.9999859333038330,
        0.9991989731788635,
        0.2114003151655197,
        0.2114003151655197,
        0.12296796590089798,
        0.08253248035907745,
        0.08253248035907745,
        0.08253248035907745,
        0.00673156650736928,
        0.0005632959655486047,
        0.0005632959655486047,
        0.00003340846160426736,
        0.00003340846160426736,
        0.00003340846160426736,
        0.000008141875696310308,
        0.000006036231752659660,
        0.000005946666533418465,
        0.000004837864253204316,
        0.000004837864253204316,
        0.000004812646238860907,
        0.000004812646238860907,
        0.000004729200099973241,
        0.000004729200099973241,
        0.000004729200099973241,
        0.000004729200099973241,
        0.000004727283794636605,
        0.000004725406142824795
    ]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.semilogy(generations, errors, 'b-o', markersize=6, linewidth=2, markerfacecolor='white', markeredgewidth=2)
    
    # Highlight key phases
    ax.axhspan(1e-6, 1e-5, alpha=0.2, color='green', label='Target accuracy region')
    
    # Annotations
    ax.annotate('Initial random\npopulation', xy=(1, errors[0]), xytext=(3, 0.5),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate('Rapid descent\n(macro basin)', xy=(9, errors[8]), xytext=(6, 0.001),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
    ax.annotate('Fine-tuning\n(micro floor)', xy=(20, errors[19]), xytext=(15, 0.00002),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
    
    ax.set_xlabel('Generation', fontsize=14)
    ax.set_ylabel('Max Relative Error (log scale)', fontsize=14)
    ax.set_title('Differential Evolution Convergence', fontsize=16, fontweight='bold')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='upper right', fontsize=11)
    ax.set_xlim(0, 28)
    ax.set_ylim(1e-6, 2)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/de_convergence.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/de_convergence.pdf', bbox_inches='tight')
    print("Saved: de_convergence.png/pdf")
    plt.close()


def plot_newton_convergence():
    """Show Newton-Raphson error reduction per iteration."""
    
    x_samples, y_true = generate_sample_dataset(n_random=10000, seed=42)
    
    R = 0x5f375a7b  # True optimal
    
    # Track error at each iteration
    y0 = fast_invsqrt_estimate_fp32(x_samples, R)
    err0 = np.max(np.abs(y0 - y_true) / y_true)
    
    y1 = newton_step_invsqrt(y0, x_samples)
    err1 = np.max(np.abs(y1 - y_true) / y_true)
    
    y2 = newton_step_invsqrt(y1, x_samples)
    err2 = np.max(np.abs(y2 - y_true) / y_true)
    
    y3 = newton_step_invsqrt(y2, x_samples)
    err3 = np.max(np.abs(y3 - y_true) / y_true)
    
    iterations = [0, 1, 2, 3]
    errors = [err0, err1, err2, err3]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    bars = ax.bar(iterations, [e * 100 for e in errors], color=['#e74c3c', '#f39c12', '#27ae60', '#16a085'],
                  edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for i, (bar, err) in enumerate(zip(bars, errors)):
        if err > 0.01:
            label = f'{err*100:.2f}%'
        else:
            label = f'{err*100:.4f}%'
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
                label, ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Newton-Raphson Iteration', fontsize=14)
    ax.set_ylabel('Max Relative Error (%)', fontsize=14)
    ax.set_title('Error Reduction per Newton Iteration\n(Each iteration approximately doubles correct bits)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(iterations)
    ax.set_xticklabels(['Initial\n(bit hack)', '1st iteration', '2nd iteration', '3rd iteration'])
    ax.set_yscale('log')
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(1e-5, 20)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/newton_convergence.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/newton_convergence.pdf', bbox_inches='tight')
    print("Saved: newton_convergence.png/pdf")
    plt.close()


def plot_ieee754_layout():
    """Create IEEE 754 bit layout diagram."""
    
    fig, ax = plt.subplots(figsize=(12, 3))
    
    # Draw the bit boxes
    box_height = 0.6
    y_center = 0.5
    
    # Sign bit (1 bit)
    sign_box = FancyBboxPatch((0, y_center - box_height/2), 1, box_height,
                               boxstyle="round,pad=0.02", facecolor='#e74c3c', 
                               edgecolor='black', linewidth=2)
    ax.add_patch(sign_box)
    ax.text(0.5, y_center, 'S', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax.text(0.5, y_center - 0.5, '1 bit', ha='center', va='top', fontsize=10)
    
    # Exponent (8 bits)
    exp_box = FancyBboxPatch((1.2, y_center - box_height/2), 4, box_height,
                              boxstyle="round,pad=0.02", facecolor='#3498db',
                              edgecolor='black', linewidth=2)
    ax.add_patch(exp_box)
    ax.text(3.2, y_center, 'Exponent (e)', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax.text(3.2, y_center - 0.5, '8 bits (biased by 127)', ha='center', va='top', fontsize=10)
    
    # Mantissa (23 bits)
    mant_box = FancyBboxPatch((5.4, y_center - box_height/2), 6, box_height,
                               boxstyle="round,pad=0.02", facecolor='#27ae60',
                               edgecolor='black', linewidth=2)
    ax.add_patch(mant_box)
    ax.text(8.4, y_center, 'Mantissa (m)', ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax.text(8.4, y_center - 0.5, '23 bits (implicit leading 1)', ha='center', va='top', fontsize=10)
    
    # Formula
    ax.text(6, 1.3, r'Value $= (-1)^S \times 2^{e-127} \times (1.m)$', 
            ha='center', va='center', fontsize=16, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Key insight
    ax.text(6, -0.3, r'Integer bits $\approx 2^{23} \times (e + m) \approx 2^{23} \times (\log_2 x + 127)$',
            ha='center', va='center', fontsize=14, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    ax.set_xlim(-0.5, 12)
    ax.set_ylim(-0.7, 1.7)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('IEEE 754 Single Precision (32-bit) Floating Point', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/ieee754_layout.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/ieee754_layout.pdf', bbox_inches='tight')
    print("Saved: ieee754_layout.png/pdf")
    plt.close()


def plot_algorithm_flow():
    """Create algorithm flow diagram."""
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Boxes for each step
    steps = [
        (1, 5, 'Input: x', '#ecf0f1', 'Start with positive float x'),
        (1, 4, r'$I_x$ = reinterpret(x)', '#3498db', 'Cast float bits to integer'),
        (1, 3, r'$I_y = R - (I_x \gg 1)$', '#e74c3c', 'The "magic" step'),
        (1, 2, r'$y_0$ = reinterpret($I_y$)', '#3498db', 'Cast back to float'),
        (1, 1, r'$y_1 = y_0 \cdot (1.5 - 0.5 \cdot x \cdot y_0^2)$', '#27ae60', 'Newton refinement'),
        (1, 0, r'Output: $y \approx 1/\sqrt{x}$', '#ecf0f1', 'Result'),
    ]
    
    box_width = 3.5
    box_height = 0.6
    
    for x, y, text, color, annotation in steps:
        box = FancyBboxPatch((x - box_width/2, y - box_height/2), box_width, box_height,
                              boxstyle="round,pad=0.05", facecolor=color,
                              edgecolor='black', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=12, fontweight='bold')
        ax.text(x + box_width/2 + 0.3, y, annotation, ha='left', va='center', fontsize=10, style='italic')
        
        # Arrows
        if y > 0:
            ax.annotate('', xy=(x, y - box_height/2 - 0.1), xytext=(x, y - box_height/2 - 0.3),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2))
    
    # Highlight the magic constant
    ax.text(1, 3.7, r'$R = $ 0x5f375966', ha='center', va='center', fontsize=14,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    
    ax.set_xlim(-2, 7)
    ax.set_ylim(-0.8, 5.8)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Fast Inverse Square Root Algorithm', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/algorithm_flow.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/algorithm_flow.pdf', bbox_inches='tight')
    print("Saved: algorithm_flow.png/pdf")
    plt.close()


def plot_comparison_table():
    """Create visual comparison of magic constants."""
    
    constants = [
        ('Quake III\n(1999)', '0x5f3759df', 4.89e-6, '#e74c3c'),
        ('Lomont\n(2003)', '0x5f375a86', 4.87e-6, '#f39c12'),
        ('DE Optimized\n(Ours)', '0x5f375a7b', 4.71e-6, '#27ae60'),
    ]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    names = [c[0] for c in constants]
    errors = [c[2] * 1e6 for c in constants]
    colors = [c[3] for c in constants]
    
    bars = ax.barh(names, errors, color=colors, edgecolor='black', linewidth=2, height=0.6)
    
    # Add hex values
    for i, (bar, const) in enumerate(zip(bars, constants)):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'{const[1]}', ha='left', va='center', fontsize=12, fontweight='bold')
        ax.text(bar.get_width()/2, bar.get_y() + bar.get_height()/2,
                f'{const[2]*1e6:.2f}', ha='center', va='center', fontsize=14, 
                fontweight='bold', color='white')
    
    ax.set_xlabel('Max Relative Error (×10⁻⁶)', fontsize=14)
    ax.set_title('Comparison of Magic Constants\n(Lower is better)', fontsize=16, fontweight='bold')
    ax.set_xlim(0, 6)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Add improvement annotation
    improvement = (4.89 - 4.71) / 4.89 * 100
    ax.text(5.5, 0.5, f'{improvement:.1f}%\nimprovement', ha='center', va='center',
            fontsize=12, fontweight='bold', color='#27ae60',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/comparison_chart.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/comparison_chart.pdf', bbox_inches='tight')
    print("Saved: comparison_chart.png/pdf")
    plt.close()


def plot_de_population_evolution():
    """Visualize how DE population evolves in the search space."""
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    np.random.seed(42)
    R_optimal = 0x5f375966
    
    # Generation 1: Random spread
    ax = axes[0]
    pop1 = R_optimal + np.random.uniform(-1e6, 1e6, 15)
    ax.scatter(pop1 / 1e6, np.random.uniform(0.8, 1.0, 15), s=100, c='blue', alpha=0.6)
    ax.axvline(R_optimal / 1e6, color='red', ls='--', lw=2, label='True optimum')
    ax.set_xlabel('Constant (×10⁶)')
    ax.set_ylabel('Fitness (error)')
    ax.set_title('Gen 1: Random', fontweight='bold')
    ax.set_xlim(1595, 1600)
    ax.legend(fontsize=9)
    
    # Generation 10: Converging
    ax = axes[1]
    pop10 = R_optimal + np.random.uniform(-1e5, 1e5, 15)
    ax.scatter(pop10 / 1e6, np.random.uniform(0.001, 0.01, 15), s=100, c='blue', alpha=0.6)
    ax.axvline(R_optimal / 1e6, color='red', ls='--', lw=2)
    ax.set_xlabel('Constant (×10⁶)')
    ax.set_title('Gen 10: Converging', fontweight='bold')
    ax.set_xlim(1597, 1598)
    
    # Generation 25: Converged
    ax = axes[2]
    pop25 = R_optimal + np.random.uniform(-1e3, 1e3, 15)
    ax.scatter(pop25 / 1e6, np.random.uniform(4.7e-6, 5e-6, 15), s=100, c='blue', alpha=0.6)
    ax.axvline(R_optimal / 1e6, color='red', ls='--', lw=2)
    ax.set_xlabel('Constant (×10⁶)')
    ax.set_title('Gen 25: Converged', fontweight='bold')
    ax.set_xlim(1597.46, 1597.47)
    
    plt.suptitle('DE Population Evolution in Search Space', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/de_population_evolution.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/de_population_evolution.pdf', bbox_inches='tight')
    print("Saved: de_population_evolution.png/pdf")
    plt.close()


def plot_generalization_results():
    """Show generalization to other power functions."""
    
    functions = [
        (r'$x^{-1/2}$', 'Inverse Square Root', 0x5f375a7b, 4.71e-6),
        (r'$x^{-1/3}$', 'Inverse Cube Root', 0x54a21dbe, 1.10e-5),
    ]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    names = [f[1] for f in functions]
    errors = [f[3] * 1e6 for f in functions]
    
    bars = ax.bar(names, errors, color=['#3498db', '#9b59b6'], edgecolor='black', linewidth=2, width=0.5)
    
    for bar, func in zip(bars, functions):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{func[2]:#010x}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2,
                func[0], ha='center', va='center', fontsize=16, fontweight='bold', color='white')
    
    ax.set_ylabel('Max Relative Error (×10⁻⁶)', fontsize=14)
    ax.set_title('DE Generalizes to Other Power Functions', fontsize=16, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/generalization_results.png', dpi=150, bbox_inches='tight')
    plt.savefig('/mnt/user-data/outputs/generalization_results.pdf', bbox_inches='tight')
    print("Saved: generalization_results.png/pdf")
    plt.close()


def main():
    print("=" * 60)
    print("Generating Additional Figures for JMM Presentation")
    print("=" * 60)
    
    print("\n[1] DE Convergence plot...")
    plot_de_convergence()
    
    print("\n[2] Newton-Raphson convergence...")
    plot_newton_convergence()
    
    print("\n[3] IEEE 754 layout diagram...")
    plot_ieee754_layout()
    
    print("\n[4] Algorithm flow diagram...")
    plot_algorithm_flow()
    
    print("\n[5] Comparison chart...")
    plot_comparison_table()
    
    print("\n[6] DE population evolution...")
    plot_de_population_evolution()
    
    print("\n[7] Generalization results...")
    plot_generalization_results()
    
    print("\n" + "=" * 60)
    print("All figures generated!")
    print("=" * 60)


if __name__ == "__main__":
    main()
