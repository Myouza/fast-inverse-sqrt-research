"""
Differential Evolution Optimizer for Magic Constant Discovery

This module provides a wrapper around scipy's differential_evolution
specifically configured for optimizing bit-manipulation magic constants.
"""

import numpy as np
from scipy.optimize import differential_evolution
from typing import Callable, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class DEResult:
    """Results from Differential Evolution optimization."""
    optimal_constant: int
    optimal_constant_hex: str
    final_error: float
    convergence_history: List[float]
    n_function_evals: int
    success: bool


class MagicConstantOptimizer:
    """
    Differential Evolution optimizer for finding optimal magic constants
    in bit-manipulation algorithms.
    """
    
    def __init__(
        self,
        population_size: int = 15,
        mutation_factor: float = 0.5,
        crossover_rate: float = 0.9,
        max_generations: int = 50,
        tolerance: float = 1e-3,
        seed: Optional[int] = None
    ):
        """
        Initialize the optimizer with DE hyperparameters.
        
        Args:
            population_size: Number of candidates in the population (Np)
            mutation_factor: Differential weight (F), typically in [0.5, 1.0]
            crossover_rate: Crossover probability (Cr), typically in [0.5, 1.0]
            max_generations: Maximum number of generations
            tolerance: Convergence tolerance
            seed: Random seed for reproducibility
        """
        self.population_size = population_size
        self.mutation_factor = mutation_factor
        self.crossover_rate = crossover_rate
        self.max_generations = max_generations
        self.tolerance = tolerance
        self.seed = seed
        self.convergence_history = []
    
    def _callback(self, xk, convergence):
        """Callback to record convergence history."""
        self.convergence_history.append(convergence)
        return False  # Don't stop early
    
    def optimize(
        self,
        objective_func: Callable[[float], float],
        bounds: Tuple[float, float]
    ) -> DEResult:
        """
        Run Differential Evolution to find the optimal magic constant.
        
        Args:
            objective_func: Function that takes a continuous r and returns error
            bounds: (low, high) bounds for the search space
            
        Returns:
            DEResult containing the optimal constant and convergence info
        """
        self.convergence_history = []
        
        result = differential_evolution(
            objective_func,
            bounds=[bounds],
            strategy='best1bin',
            maxiter=self.max_generations,
            popsize=self.population_size,
            mutation=self.mutation_factor,
            recombination=self.crossover_rate,
            tol=self.tolerance,
            seed=self.seed,
            callback=self._callback,
            disp=False,
            polish=False,  # Don't use L-BFGS-B polishing (not suitable for discrete)
            updating='deferred'
        )
        
        # Round to integer constant
        optimal_int = int(round(result.x[0]))
        
        return DEResult(
            optimal_constant=optimal_int,
            optimal_constant_hex=f"0x{optimal_int:08x}",
            final_error=result.fun,
            convergence_history=self.convergence_history,
            n_function_evals=result.nfev,
            success=result.success
        )


def generate_sample_dataset(
    n_random: int = 200000,
    exponent_range: Tuple[int, int] = (-10, 10),
    log_uniform_range: Tuple[float, float] = (1e-3, 1e3),
    seed: Optional[int] = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate the mixed dataset as described in the paper:
    1. Exact powers of 2 (exponent anchors)
    2. Log-uniform random samples
    
    Args:
        n_random: Number of log-uniform random samples
        exponent_range: Range of exponents for 2^k samples
        log_uniform_range: (min, max) range for log-uniform samples
        seed: Random seed
        
    Returns:
        Tuple of (x_samples, y_true) where y_true = 1/sqrt(x)
    """
    rng = np.random.default_rng(seed)
    
    # Exponent anchors: 2^k for k in range
    k_values = np.arange(exponent_range[0], exponent_range[1] + 1)
    x_powers = np.float32(2.0 ** k_values)
    
    # Log-uniform random samples
    log_min, log_max = np.log(log_uniform_range[0]), np.log(log_uniform_range[1])
    u = rng.uniform(log_min, log_max, n_random)
    x_random = np.float32(np.exp(u))
    
    # Combine
    x_samples = np.concatenate([x_powers, x_random])
    
    # Ground truth (computed in single precision)
    y_true = np.float32(1.0 / np.sqrt(x_samples))
    
    return x_samples, y_true


def generate_fp16_dataset(
    n_random: int = 10000,
    exponent_range: Tuple[int, int] = (-5, 5),
    seed: Optional[int] = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate dataset for FP16 optimization.
    """
    rng = np.random.default_rng(seed)
    
    # Exponent anchors
    k_values = np.arange(exponent_range[0], exponent_range[1] + 1)
    x_powers = np.float16(2.0 ** k_values)
    
    # Log-uniform random samples (narrower range for FP16)
    log_min, log_max = np.log(1e-2), np.log(1e2)
    u = rng.uniform(log_min, log_max, n_random)
    x_random = np.float16(np.exp(u))
    
    x_samples = np.concatenate([x_powers, x_random])
    y_true = np.float32(1.0 / np.sqrt(x_samples.astype(np.float32)))
    
    return x_samples, y_true


def generate_cuberoot_dataset(
    n_random: int = 200000,
    exponent_range: Tuple[int, int] = (-10, 10),
    log_uniform_range: Tuple[float, float] = (1e-3, 1e3),
    seed: Optional[int] = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate dataset for inverse cube root optimization.
    """
    rng = np.random.default_rng(seed)
    
    k_values = np.arange(exponent_range[0], exponent_range[1] + 1)
    x_powers = np.float32(2.0 ** k_values)
    
    log_min, log_max = np.log(log_uniform_range[0]), np.log(log_uniform_range[1])
    u = rng.uniform(log_min, log_max, n_random)
    x_random = np.float32(np.exp(u))
    
    x_samples = np.concatenate([x_powers, x_random])
    
    # Ground truth: x^(-1/3)
    y_true = np.float32(x_samples ** (-1.0/3.0))
    
    return x_samples, y_true
