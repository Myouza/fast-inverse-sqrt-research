# Fast Inverse Square Root Research

A Python implementation for optimizing the "magic constant" in the fast inverse square root algorithm using Differential Evolution.

## Overview

The fast inverse square root algorithm, famously used in Quake III Arena, computes `1/√x` using bit manipulation and Newton's method. At its core is a "magic number" that initializes the approximation:

```c
float Q_rsqrt(float number) {
    long i;
    float x2, y;
    const float threehalfs = 1.5F;

    x2 = number * 0.5F;
    y = number;
    i = *(long*)&y;                       // evil floating point bit hack
    i = 0x5f3759df - (i >> 1);            // what the f**k?
    y = *(float*)&i;
    y = y * (threehalfs - (x2 * y * y));  // 1st Newton iteration
    return y;
}
```

This repository implements the methodology from the JMM 2026 paper *"Optimizing the Magic Constant in Fast Inverse Square Root Using Differential Evolution"* by Xuanlin Zhu.

## The Log-Aliasing Theory

### Why Does the Bit Hack Work?

The key insight is that **IEEE 754 floating-point bit patterns approximate fixed-point logarithms**.

For a positive float `x = 2^e × (1 + m)` where:
- `e` is the exponent (8 bits, biased by 127)
- `m` is the mantissa (23 bits, representing the fractional part)

The integer interpretation of the bits is approximately:
```
I_x ≈ 2²³ × (e + m + 127) ≈ 2²³ × (log₂(x) + σ + 127)
```

where `σ ≈ 0.0450466` is a small correction factor.

### The Magic Constant Derivation

Since `1/√x = x^(-1/2)`, we have:
```
log₂(1/√x) = -½ log₂(x)
```

The bit hack computes:
```
I_y = Magic - (I_x >> 1)
```

This is approximately:
```
I_y ≈ Magic - ½ × 2²³ × (log₂(x) + σ + 127)
```

For this to produce the bits of `y ≈ 1/√x`, we need:
```
Magic ≈ (3/2) × 2²³ × (127 + σ)
```

The optimal value, found by Differential Evolution: **`0x5f375966`**

## Repository Structure

```
/fast-inverse-sqrt-research
│
├── /src
│   ├── __init__.py          # Package exports
│   ├── optimizer.py         # Differential Evolution wrapper
│   ├── bit_manipulation.py  # Float ↔ Int conversion utilities
│   ├── objectives.py        # Newton steps and error functions
│   └── theoretical.py       # Chebyshev derivation & warm-start utilities
│
├── /experiments
│   ├── 01_find_invsqrt_constant.py      # Main: Find 0x5f375966
│   ├── 02_validate_fp16_brute_force.py  # Validate DE vs brute force
│   ├── 03_find_cuberoot_constant.py     # Generalize to x^(-1/3)
│   ├── 04_benchmark_latency.py          # Performance comparison
│   └── 05_chebyshev_comparison.py       # Compare DE vs theoretical baseline
│
├── /plots
│   ├── plot_landscape.py              # Visualize the "jagged valley"
│   ├── plot_log_theory.py             # Visualize the log linearization
│   └── plot_chebyshev_comparison.py   # Strategic vs Greedy visualization
│
├── /docs
│   └── CHEBYSHEV_DERIVATION.md   # Mathematical derivation of theoretical constant
│
├── /figures                       # Generated visualizations
│
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

### Experiment 1: Find the Optimal Constant

```bash
python experiments/01_find_invsqrt_constant.py
```

Expected output:
```
Optimal Magic Constant: 0x5f375966
Worst-case Rel. Error:  4.7254 × 10⁻⁶
```

### Experiment 2: Validate Against Brute Force (FP16)

```bash
python experiments/02_validate_fp16_brute_force.py
```

This proves DE finds the true global optimum by comparing against exhaustive search on 16-bit floats.

### Experiment 3: Inverse Cube Root

```bash
python experiments/03_find_cuberoot_constant.py
```

Demonstrates the method generalizes to any power law function.

### Experiment 4: Performance Benchmark

```bash
python experiments/04_benchmark_latency.py
```

Compares the bit-hack against standard library `1/sqrt(x)`.

### Experiment 5: Chebyshev Baseline Comparison

```bash
python experiments/05_chebyshev_comparison.py
```

Compares DE-optimized constants against the theoretically "optimal" Chebyshev-derived constant, demonstrating:
- The **Strategic vs Greedy** trade-off
- Why the theoretical constant fails in practice
- Warm-start acceleration of DE convergence

## Generating Visualizations

### The "Jagged Valley" (Error Landscape)

```bash
python plots/plot_landscape.py
```

Shows why gradient descent fails: the error surface is non-smooth with many local minima.

### The Log Linearization

```bash
python plots/plot_log_theory.py
```

Visualizes the mathematical foundation: IEEE 754 bits ≈ fixed-point logarithm.

### Strategic vs Greedy Comparison

```bash
python plots/plot_chebyshev_comparison.py
```

Generates visualizations comparing DE against the theoretical Chebyshev baseline:
- `linearization_approximation.png` - The log₂(1+m) ≈ m + σ approximation
- `chebyshev_initial_error.png` - Initial approximation error comparison
- `chebyshev_newton1_error.png` - Error after Newton iteration (the "DE Win")
- `strategic_vs_greedy.png` - Side-by-side comparison
- `error_bar_comparison.png` - Bar chart of errors at each stage

## Key Results

| Constant | Source | Worst-Case Error (2 iterations) |
|----------|--------|--------------------------------|
| `0x5f37bcb6` | Chebyshev (Theory) | 6.24 × 10⁻⁶ |
| `0x5f3759df` | Quake III | 4.79 × 10⁻⁶ |
| `0x5f375a86` | Lomont | 4.79 × 10⁻⁶ |
| `0x5f375966` | **DE (ours)** | **4.73 × 10⁻⁶** |

## Key Insights

### Strategic vs Greedy Optimization

The Chebyshev-derived constant (`0x5f37bcb6`) is "theoretically optimal" for the log-linear approximation step. However, DE finds a **better constant** (`0x5f375966`) for the overall algorithm including Newton iteration.

| Stage | Chebyshev | DE | Winner |
|-------|-----------|-----|--------|
| Initial (y₀) | 3.64% | **3.44%** | DE |
| After 1 Newton (y₁) | 0.201% | **0.175%** | DE |
| After 2 Newton (y₂) | 6.24×10⁻⁶ | **4.73×10⁻⁶** | DE |

**Why?** The Chebyshev derivation optimizes a **proxy objective** (the linearization error), not the **true objective** (final algorithm error). DE optimizes what actually matters.

### Bit-Shift Truncation Bias

The bit-shift operation `(I_x >> 1)` introduces **systematic truncation bias** that the mathematical derivation ignores:

```
Mathematical model:  I_y = R - I_x/2      (exact division)
Hardware reality:    I_y = R - (I_x >> 1) (integer truncation)
```

For odd integer representations, truncation discards the LSB, creating positive bias. DE automatically learns to **lower the constant** by ~25,000 to compensate:

```
R_chebyshev = 0x5F37BCB6  (theoretical)
R_DE        = 0x5F375966  (hardware-optimized)
Difference  = -25,424     (compensation for truncation)
```

### Warm-Start Acceleration

By initializing DE near the theoretical Chebyshev constant instead of random initialization:
- Convergence: **8 generations** vs 22 generations
- Evaluations: **135** vs 345
- Speedup: **2.5×** faster

```python
from src.theoretical import warm_start_population, compute_chebyshev_constant_fp32

# Warm start: initialize near theoretical optimum
R_cheby = compute_chebyshev_constant_fp32()  # 0x5F37BCB6
population = warm_start_population(center=R_cheby, spread=50000)
```

### Modern Relevance: Agile Hardware Design

This framework enables **automated constant generation** for custom floating-point formats:

1. **FP8/FP4 AI Accelerators**: Non-standard formats break hand-derived constants
2. **Hardware Design Iteration**: Change bit-width → regenerate constants in <1 second
3. **Removes Human-in-the-Loop**: No mathematician needed for each format variation

The DE optimizer acts as a **"Constant Compiler"** for the agile hardware design pipeline.

## Why Differential Evolution?

The objective function has these challenging properties:

1. **Discrete**: The magic constant must be an integer
2. **Non-smooth**: Small changes cause discontinuous error jumps
3. **Many local minima**: The "jagged valley" has thousands of local optima
4. **No gradient**: Floor/rounding operations destroy derivative information

Differential Evolution handles all these challenges because it:
- Uses global population-based search
- Doesn't require gradients
- Naturally explores discrete spaces when combined with rounding

## Citation

```bibtex
@inproceedings{zhu2026optimizing,
  title={Optimizing the Magic Constant in Fast Inverse Square Root Using Differential Evolution},
  author={Zhu, Xuanlin},
  booktitle={Joint Mathematics Meetings},
  year={2026},
  note={AMS Special Session on Applied Mathematics for Digital Twins}
}
```

## References

1. id Software. Quake III Arena GPL source release. GitHub, 2005.
2. Lomont, C. Fast inverse square root. Technical report, 2003.
3. Storn, R. and Price, K. Differential Evolution—A Simple and Efficient Heuristic. Journal of Global Optimization, 1997.

## License

MIT License
