# Chebyshev Derivation of the Theoretical Optimal Constant

This document derives the "theoretically optimal" magic constant for the fast inverse square root algorithm using Chebyshev equioscillation. Understanding this derivation is crucial because:

1. It establishes the **analytical baseline** that DE improves upon
2. It reveals **why the theoretical optimum fails** in practice (bit-shift truncation)
3. It provides a **warm start point** for DE optimization

## 1. The Log-Linear Approximation

### IEEE 754 Bit Interpretation

For a positive float `x = 2^(e-127) × (1 + m)`, the integer interpretation of its bits is:

```
I_x = 2²³ × e + M
```

where `e` is the biased exponent (8 bits) and `M` is the mantissa bits (23 bits, representing `m = M/2²³`).

This can be rewritten as:

```
I_x = 2²³ × (e + m)
```

### The Logarithm Connection

Taking log₂ of the float value:

```
log₂(x) = (e - 127) + log₂(1 + m)
```

The key insight is that `log₂(1 + m)` for `m ∈ [0, 1)` can be approximated linearly:

```
log₂(1 + m) ≈ m + σ
```

where `σ` is a small correction factor. Therefore:

```
log₂(x) ≈ e + m - 127 + σ
```

And the integer bits encode:

```
I_x ≈ 2²³ × (log₂(x) + 127 - σ)
```

## 2. Deriving the Magic Constant

### The Goal

We want `y = x^(-1/2)`, which means:

```
log₂(y) = -½ × log₂(x)
```

### The Bit Manipulation

The algorithm computes:

```
I_y = R - (I_x >> 1)
```

Using our log interpretation:

```
I_y ≈ R - ½ × 2²³ × (log₂(x) + 127 - σ)
```

For this to produce `y ≈ x^(-1/2)`, we need:

```
2²³ × (log₂(y) + 127 - σ) = R - ½ × 2²³ × (log₂(x) + 127 - σ)
```

Substituting `log₂(y) = -½ log₂(x)`:

```
2²³ × (-½ log₂(x) + 127 - σ) = R - ½ × 2²³ × (log₂(x) + 127 - σ)
```

Expanding:

```
-½ × 2²³ × log₂(x) + 2²³ × (127 - σ) = R - ½ × 2²³ × log₂(x) - ½ × 2²³ × (127 - σ)
```

The `log₂(x)` terms cancel, leaving:

```
2²³ × (127 - σ) = R - ½ × 2²³ × (127 - σ)
```

Solving for R:

```
R = (3/2) × 2²³ × (127 - σ)
```

Or equivalently:

```
R = (3/2) × L × (B - σ)
```

where `L = 2²³` and `B = 127`.

## 3. Finding the Optimal σ (Chebyshev Method)

### The Optimization Problem

The linearization `log₂(1 + m) ≈ m + σ` introduces error. We want to find `σ` that minimizes the **maximum error** (L∞ norm) over `m ∈ [0, 1)`.

Define the error function:

```
E(m) = log₂(1 + m) - (m + σ)
```

### Finding the Critical Point

Taking the derivative:

```
E'(m) = 1/((1 + m) × ln(2)) - 1
```

Setting `E'(m) = 0`:

```
1/((1 + m) × ln(2)) = 1
1 + m = 1/ln(2)
m* = 1/ln(2) - 1 ≈ 0.44269504
```

### The Equioscillation Condition

For minimax optimality (Chebyshev criterion), the maximum positive error must equal the magnitude of the maximum negative error:

```
E(m*) = -E(0)
```

At the endpoints and critical point:
- `E(0) = log₂(1) - (0 + σ) = -σ`
- `E(1) = log₂(2) - (1 + σ) = 1 - 1 - σ = -σ`
- `E(m*) = log₂(1 + m*) - (m* + σ)`

The equioscillation condition gives:

```
log₂(1 + m*) - m* - σ = σ
```

Therefore:

```
2σ = log₂(1 + m*) - m*
```

### Computing σ

```
m* = 1/ln(2) - 1 ≈ 0.4426950408889634

log₂(1 + m*) = log₂(1/ln(2)) = -log₂(ln(2)) ≈ 0.5287712379549449

2σ = 0.5287712379549449 - 0.4426950408889634 ≈ 0.08607619706598151

σ_chebyshev ≈ 0.04303809853299075
```

Rounding to commonly cited precision:

```
σ ≈ 0.0430357
```

### The Theoretical Optimal Constant

```
R_chebyshev = (3/2) × 2²³ × (127 - 0.0430357)
            = 1.5 × 8388608 × 126.9569643
            ≈ 1597463151
            = 0x5F38146F
```

## 4. Why the Theoretical Optimum Fails

### The Problem: Bit-Shift Truncation

The derivation assumes **exact division by 2**:

```
Mathematical model:  I_y = R - I_x/2
Hardware reality:    I_y = R - (I_x >> 1)
```

The bit-shift `>> 1` performs **integer truncation** (floor division), not exact division.

### The Systematic Bias

For inputs with **odd** integer representations, the truncation discards the LSB:

```
I_x = 2k + 1  (odd)
I_x >> 1 = k  (truncates the 1)
I_x / 2 = k + 0.5  (exact)
```

This means `(I_x >> 1)` is systematically **smaller** than `I_x/2` for odd values, making the result `R - (I_x >> 1)` systematically **larger** (positive bias).

### DE's Correction

Differential Evolution, by optimizing the **actual hardware behavior** rather than the mathematical model, automatically discovers a **lower constant** that compensates for this truncation bias:

```
R_chebyshev = 0x5F38146F  (theoretical)
R_DE        = 0x5F375966  (optimized for hardware)

Difference: 0x5F38146F - 0x5F375966 = 0xBB09 = 47881
```

DE lowered the constant by ~48000 to compensate for the positive bias introduced by bit truncation.

## 5. The Strategic vs Greedy Trade-off

### Greedy: Chebyshev Approach
- Optimizes the **initial approximation** (y₀)
- Minimizes error of the log-linear step
- Ignores Newton-Raphson behavior

### Strategic: DE Approach  
- Optimizes the **final output** (after Newton iterations)
- Accepts worse initial error if it improves final accuracy
- Accounts for hardware truncation effects

### Empirical Comparison

| Metric | Chebyshev | DE | Winner |
|--------|-----------|-----|--------|
| Initial Error (y₀) | **3.43%** | 3.85% | Chebyshev |
| After 1 Newton (y₁) | 0.22% | **0.17%** | DE |
| After 2 Newton (y₂) | Higher peaks | **Lower peaks** | DE |

The Chebyshev constant wins the "greedy" battle (best y₀) but loses the "strategic" war (best final output).

## 6. Warm Starting DE

Since the Chebyshev constant is close to optimal, we can use it to **warm start** the DE search:

```python
# Instead of random initialization across full range:
population = uniform(0x00800000, 0x7f800000)

# Initialize near the theoretical optimum:
R_chebyshev = 0x5F38146F
population = normal(R_chebyshev, sigma=50000)
```

This skips the "macro descent" phase and goes directly to fine-tuning, potentially reducing evaluations from ~375 to ~50.

## References

1. Lomont, C. "Fast Inverse Square Root." Technical Report, 2003.
2. McEniry, C. "The Mathematics Behind the Fast Inverse Square Root Function Code." 2007.
3. Walczyk, C. et al. "Improving the Accuracy of the Fast Inverse Square Root by Modifying Newton-Raphson Corrections." 2019.
