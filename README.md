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
│   └── objectives.py        # Newton steps and error functions
│
├── /experiments
│   ├── 01_find_invsqrt_constant.py      # Main: Find 0x5f375966
│   ├── 02_validate_fp16_brute_force.py  # Validate DE vs brute force
│   ├── 03_find_cuberoot_constant.py     # Generalize to x^(-1/3)
│   └── 04_benchmark_latency.py          # Performance comparison
│
├── /plots
│   ├── plot_landscape.py    # Visualize the "jagged valley"
│   └── plot_log_theory.py   # Visualize the log linearization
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

## Key Results

| Constant | Source | Worst-Case Error (2 iterations) |
|----------|--------|--------------------------------|
| `0x5f3759df` | Quake III | 4.89 × 10⁻⁶ |
| `0x5f375a86` | Lomont | 4.87 × 10⁻⁶ |
| `0x5f375966` | **DE (ours)** | **4.73 × 10⁻⁶** |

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
