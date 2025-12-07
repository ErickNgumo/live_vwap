import numpy as np
from numba import jit

@jit(nopython=True)
def calculate_vwap_sigma(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray):
    """
    Calculates VWAP (daily anchored) and the rolling Sigma (std dev of 
    close from VWAP) using Welford's method for numerical stability.

    This function requires the full dataset for the current day up to the 
    latest closed bar for accurate anchoring.
    
    Args:
        high (np.ndarray): Array of high prices.
        low (np.ndarray): Array of low prices.
        close (np.ndarray): Array of close prices.
        volume (np.ndarray): Array of synchronized Dukascopy volumes.

    Returns:
        tuple[np.ndarray, np.ndarray]: Arrays for VWAP and Sigma.
    """
    n = len(close)
    vwap = np.zeros(n, dtype=np.float64)
    sigma = np.zeros(n, dtype=np.float64)

    typical_price = (high + low + close) / 3.0
    cum_vol = 0.0
    cum_pv = 0.0 # Cumulative Price * Volume

    # Welford's variables for online variance calculation
    count = 0
    mean_dev = 0.0
    m2 = 0.0 # Sum of squares of differences from the current mean

    for i in range(n):
        # 1. Update VWAP (Daily Anchor)
        cum_vol += volume[i]
        cum_pv += typical_price[i] * volume[i]
        
        # Calculate VWAP
        vwap[i] = cum_pv / cum_vol if cum_vol > 0 else close[i]

        # 2. Update Sigma (Welford's Algorithm)
        deviation = close[i] - vwap[i]

        count += 1
        
        # Welford's update
        delta = deviation - mean_dev
        mean_dev += delta / count
        delta2 = deviation - mean_dev
        m2 += delta * delta2

        if count < 4:
            # Need at least 4 bars to calculate sample variance (as per backtest logic)
            sigma[i] = np.nan
        elif m2 <= 0:
            # Avoid sqrt of negative or zero variance
            sigma[i] = np.nan 
        else:
            # Calculate sample standard deviation (using N-1 correction)
            variance = m2 / (count - 1)
            sigma[i] = np.sqrt(variance)

    return vwap, sigma