"""Fast Inverse Square Root - Core Functions"""
import numpy as np

FP32_LOW = 0x00800000
FP32_HIGH = 0x7f800000

def float_to_int(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)

def int_to_float(i):
    return np.asarray(i, dtype=np.uint32).view(np.float32)

def clamp_to_valid_fp32(R):
    return max(FP32_LOW, min(R, FP32_HIGH - 1))

def newton_step_invsqrt(y, x):
    return y * (1.5 - 0.5 * x * y * y)

def fast_invsqrt_estimate_fp32(x, magic):
    I_x = float_to_int(x)
    I_y = np.uint32(magic) - (I_x >> 1)
    return int_to_float(I_y)

def generate_sample_dataset(n_random=20000, exponent_range=(-10, 10), seed=42):
    rng = np.random.default_rng(seed)
    k_values = np.arange(exponent_range[0], exponent_range[1] + 1)
    x_powers = np.float32(2.0 ** k_values)
    log_min, log_max = np.log(1e-3), np.log(1e3)
    u = rng.uniform(log_min, log_max, n_random)
    x_random = np.float32(np.exp(u))
    x_samples = np.concatenate([x_powers, x_random])
    y_true = np.float32(1.0 / np.sqrt(x_samples))
    return x_samples, y_true
