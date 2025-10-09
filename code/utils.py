import numpy as np
from dataclasses import dataclass
from typing import Callable, Tuple, Optional, Literal
from math import exp, sqrt, log
from scipy.stats import norm

# -----------------------
# Payoffs definitions
# -----------------------
def payoff_european_call(ST: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(ST - K, 0.0)

def payoff_binary_call_cash_or_nothing(ST: np.ndarray, K: float, cash: float = 1.0) -> np.ndarray:
    return (ST > K).astype(float) * cash

# -----------------------
# Black-Scholes Solution (exact reference)
# -----------------------
def bs_call_price(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return max(S0 - K, 0.0)
    d1 = (log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return S0 * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)

def bs_digital_call_cash_or_nothing(S0: float, K: float, T: float, r: float, sigma: float, cash: float = 1.0) -> float:
    if T <= 0 or sigma <= 0:
        return (S0 > K) * cash * exp(-r * T)
    d2 = (log(S0 / K) + (r - 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    return cash * exp(-r * T) * norm.cdf(d2)

# -----------------------
# Simulations of GBM with different methods
# -----------------------
RNG = np.random.default_rng # random number generator factory
MethodType = Literal["closeForm", "euler", "milstein"] # allowed simulation methods
def _draw_normals(n: int, antithetic: bool, rng: np.random.Generator) -> np.ndarray:
    """
    Generate n (or 2n if antithetic) standard normal random variables
    using the provided random number generator.
    """
    z = rng.standard_normal(n)
    if antithetic:
        z = np.concatenate([z, -z], axis=0)
    return z

def simulate_ST_close_form(
    S0: float, r: float, sigma: float, T: float,
    n_paths: int, n_steps: int,
    antithetic: bool = False, seed: Optional[int] = None,
    return_paths: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate terminal stock prices S_T using the exact solution of the GBM SDE.
    Here, for consistency with other methods, we still use n_steps to generate
    intermediate steps, although they are not strictly necessary.
    """
    rng = RNG(seed)
    dt = T / n_steps
    if antithetic and (n_paths % 2 != 0):
        n_paths += 1 # ensure even number of paths for antithetic variates
    m = n_paths // 2 if antithetic else n_paths # number of independent normals needed

    if return_paths: 
        # paths matrix to store all trajectories 
        paths = np.full((n_paths, n_steps + 1), S0, dtype=float)
        for t in range(1, n_steps + 1):
            Z = _draw_normals(m, antithetic, rng)
            paths[:, t] = paths[:, t-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
        ST = paths[:, -1]
        return ST, paths
    
    else:
        ST = np.full(n_paths, S0, dtype=float)
        for t in range(1, n_steps + 1):
            Z = _draw_normals(m, antithetic, rng)
            ST = ST * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
        return ST, np.array([]) 

def simulate_ST_euler(
    S0: float, r: float, sigma: float, T: float,
    n_paths: int, n_steps: int,
    antithetic: bool = False, seed: Optional[int] = None,
    return_paths: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate terminal stock prices S_T using the Euler-Maruyama discretization of the GBM SDE.
    Here, we don't enforce positivity of the stock price in order to keep comparability with other methods.
    """
    rng = RNG(seed)
    dt = T / n_steps
    if antithetic and (n_paths % 2 != 0):
        n_paths += 1 # ensure even number of paths for antithetic variates
    m = n_paths // 2 if antithetic else n_paths # number of independent normals needed

    if return_paths: 
        # paths matrix to store all trajectories 
        paths = np.full((n_paths, n_steps + 1), S0, dtype=float)
        for t in range(1, n_steps + 1):
            Z = _draw_normals(m, antithetic, rng)
            paths[:, t] = paths[:, t-1] * (1.0 + r * dt + sigma * np.sqrt(dt) * Z)
        ST = paths[:, -1]
        return ST, paths
    else:
        ST = np.full(n_paths, S0, dtype=float)
        for t in range(1, n_steps + 1):
            Z = _draw_normals(m, antithetic, rng)
            ST = ST * (1.0 + r * dt + sigma * np.sqrt(dt) * Z)
        return ST, np.array([])

def simulate_ST_milstein(
    S0: float, r: float, sigma: float, T: float,
    n_paths: int, n_steps: int,
    antithetic: bool = False, seed: Optional[int] = None,
    return_paths: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate terminal stock prices S_T using the Milstein discretization of the GBM SDE.
    """
    rng = RNG(seed)
    dt = T / n_steps
    if antithetic and (n_paths % 2 != 0):
        n_paths += 1 # ensure even number of paths for antithetic variates
    m = n_paths // 2 if antithetic else n_paths # number of independent normals needed

    if return_paths:
        # paths matrix to store all trajectories 
        paths = np.full((n_paths, n_steps + 1), S0, dtype=float)
        for t in range(1, n_steps + 1):
            Z = _draw_normals(m, antithetic, rng)
            corr = 0.5 * sigma**2 * (Z**2 - 1.0) * dt
            paths[:, t] = paths[:, t-1] * (1.0 + r * dt + sigma * np.sqrt(dt) * Z + corr)

        ST = paths[:, -1]
        return ST, paths
    else:
        ST = np.full(n_paths, S0, dtype=float)
        for t in range(1, n_steps + 1):
            Z = _draw_normals(m, antithetic, rng)
            corr = 0.5 * sigma**2 * (Z**2 - 1.0) * dt
            ST = ST * (1.0 + r * dt + sigma * np.sqrt(dt) * Z + corr)
        return ST, np.array([])

# -----------------------
# Pricers Monte Carlo
# -----------------------
@dataclass
class MCResult:
    """
    class for Monte Carlo pricing results
    """
    price: float # estimated price
    stderr: float # standard error of the estimate
    conf95: Tuple[float, float] # 95% confidence interval
    n_paths: int # number of paths used

def _discounted_stats(payoffs: np.ndarray, r: float, T: float) -> MCResult:
    """
    Compute discounted price statistics from payoffs.
    """
    disc = exp(-r * T) # discount factor
    y = disc * payoffs # discounted payoffs 
    mean = float(np.mean(y)) # mean price 
    std = float(np.std(y, ddof=1)) # sample standard deviation 
    n = len(y) # number of paths 
    stderr = std / sqrt(n) if n > 1 else 0.0 # standard error
    return MCResult(
        price=mean,
        stderr=stderr,
        conf95=(mean - 1.96 * stderr, mean + 1.96 * stderr),
        n_paths=n
    )

def _simulate_ST(method: MethodType, **kwargs) -> np.ndarray:
    """
    Simulate terminal stock prices S_T using the specified method.
    """
    if method == "closeForm":
        S, _ = simulate_ST_close_form(**kwargs)
        return S
    elif method == "euler":
        S, _ = simulate_ST_euler(**kwargs)
        return S
    elif method == "milstein":
        S, _ = simulate_ST_milstein(**kwargs)
        return S
    else:
        # should not happen due to type checking with Literal in MethodType 
        raise ValueError("method must be 'closeForm', 'euler', or 'milstein'")

def price_european_call_mc(
    S0: float, K: float, T: float, r: float, sigma: float,
    method: MethodType = "closeForm",
    n_paths: int = 200_000, n_steps: int = 252,
    antithetic: bool = True, seed: Optional[int] = None
) -> MCResult:
    """
    Price a European call option using Monte Carlo simulation.
    """
    kwargs = dict(S0=S0, r=r, sigma=sigma, T=T, n_paths=n_paths, n_steps=n_steps,
                  antithetic=antithetic, seed=seed)
    ST = _simulate_ST(method, **kwargs)
    return _discounted_stats(payoff_european_call(ST, K), r, T)

def price_binary_call_mc(
    S0: float, K: float, T: float, r: float, sigma: float,
    method: MethodType = "closeForm",
    n_paths: int = 200_000, n_steps: int = 252,
    cash: float = 1.0,
    antithetic: bool = True, seed: Optional[int] = None
) ->MCResult:
    """
    Price a binary cash-or-nothing call option using Monte Carlo simulation.
    """
    kwargs = dict(S0=S0, r=r, sigma=sigma, T=T, n_paths=n_paths, n_steps=n_steps,
                  antithetic=antithetic, seed=seed)
    ST = _simulate_ST(method, **kwargs)
    return _discounted_stats(payoff_binary_call_cash_or_nothing(ST, K, cash), r, T)

if __name__ == "__main__":
    """
    Simple tests and comparisons
    1) Compare MC prices with Black-Scholes reference
    2) Compare different simulation methods
    """
    # parameters
    S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    # black-scholes (reference)
    bs_call = bs_call_price(S0, K, T, r, sigma)
    bs_bin  = bs_digital_call_cash_or_nothing(S0, K, T, r, sigma)
    print(bs_call, bs_bin)

    # close form
    res_call_exact = price_european_call_mc(S0,K,T,r,sigma, method="closeForm", n_paths=200_000, n_steps=1, antithetic=True, seed=42)
    res_bin_exact  = price_binary_call_mc  (S0,K,T,r,sigma, method="closeForm", n_paths=200_000, n_steps=1, antithetic=True, seed=42)
    print(res_call_exact.price, res_bin_exact.price)

    # Euler 
    res_call_euler = price_european_call_mc(S0,K,T,r,sigma, method="euler", n_paths=200_000, n_steps=252, antithetic=True, seed=42)
    res_bin_euler  = price_binary_call_mc  (S0,K,T,r,sigma, method="euler", n_paths=200_000, n_steps=252, antithetic=True, seed=42)
    print(res_call_euler.price, res_bin_euler.price)

    # Milstein
    res_call_milstein = price_european_call_mc(S0,K,T,r,sigma, method="milstein", n_paths=200_000, n_steps=252, antithetic=True, seed=42)
    res_bin_milstein  = price_binary_call_mc  (S0,K,T,r,sigma, method="milstein", n_paths=200_000, n_steps=252, antithetic=True, seed=42)
    print(res_call_milstein.price, res_bin_milstein.price)


