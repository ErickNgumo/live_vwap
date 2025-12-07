import pandas as pd
import numpy as np
import ta
import joblib
import os
from numba import jit
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- CONFIGURATION ---
MODEL_PATH = "C:/Users/Ngumo/Regime_detection/models/random_forest_model.pkl"
SCALER_PATH = "C:/Users/Ngumo/Regime_detection/models/scaler.pkl"

# Feature list (MUST match training order exactly)
FEATURES = ['rsi', 'ma_slope', 'adx', 'bb_width', 'r2', 'vwap_grad', 'range_ratio']

# Map Model Output (-1, 0, 1) -> Execution Engine Logic (1, 2, 0)
# Model: 1=Up, -1=Down, 0=Range
# Engine: 1=Up, 2=Down, 0=Range
PREDICTION_MAP = {
    1: 1,   # Trend Up
    -1: 2,  # Trend Down (Engine expects 2)
    0: 0    # Range
}

# --- GLOBAL MODEL LOADING ---
rf_model = None
scaler = None

def load_models():
    """Loads the model and scaler into global variables."""
    global rf_model, scaler
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            rf_model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            logging.info("✓ Models loaded successfully.")
            return True
        else:
            logging.error(f"❌ Model files missing in 'models/' directory.")
            return False
    except Exception as e:
        logging.error(f"❌ Error loading models: {e}")
        return False

# Load models on import
load_models()


# --- NUMBA OPTIMIZED R-SQUARED (Exact copy from training) ---
@jit(nopython=True)
def _rolling_r2_core(values, window):
    n = len(values)
    result = np.full(n, np.nan)
    x = np.arange(window, dtype=np.float64)
    x_mean = x.mean()
    x_centered = x - x_mean
    x_ss = np.sum(x_centered ** 2)

    for i in range(window, n):
        y = values[i - window:i]
        y_mean = y.mean()
        y_centered = y - y_mean
        y_ss = np.sum(y_centered ** 2)
        if y_ss == 0:
            result[i] = 0
            continue
        numerator = np.sum(x_centered * y_centered)
        r = numerator / np.sqrt(x_ss * y_ss)
        result[i] = r * r
    return result

def rolling_r2_numba(series, window=50):
    values = series.values.astype(np.float64)
    result = _rolling_r2_core(values, window)
    return pd.Series(result, index=series.index)


# --- FEATURE ENGINEERING ---
# In live_regime_detector.py

import pandas as pd
import numpy as np # <-- Ensure numpy is imported in this file

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all features required for the Regime Detection Model.
    
    Args:
        df: DataFrame containing price and volume data (must have 'close' and 'volume').
        
    Returns:
        pd.DataFrame: DataFrame with all model features appended.
    """
    # 1. RSI (14)
    df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    # 2. MA Slope (MA10 - MA50)
    # --- Moving Averages and Slope ---
    df['ma_short'] = df['close'].rolling(window=10).mean()
    df['ma_long'] = df['close'].rolling(window=50).mean()
    df['ma_slope'] = df['ma_long'].diff(periods=10) # Slope over 10 bars

    # 3. ADX (14)
    adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
    df['adx'] = adx.adx()# 3. ADX (14)
    adx = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
    df['adx'] = adx.adx()

    # 4. Bollinger Band Width (50, 2)
    bb = ta.volatility.BollingerBands(df['close'], window=50, window_dev=2)
    df['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / df['close']

    # 5. Rolling R² (50) - Numba Optimized
    df['r2'] = rolling_r2_numba(df['close'], window=50)
    # 6. VWAP Gradient
    # --- VWAP Gradient (Robust Calculation) ---
    # We calculate VWAP from scratch using the full buffer for continuous features.
    cumulative_pv = (df['close'] * df['volume']).cumsum()
    cumulative_volume = df['volume'].cumsum()
    
    # Use np.divide for safe division to prevent ZeroDivisionError.
    # If cumulative_volume is 0, the result for vwap is automatically 0.0.
    df['vwap'] = np.divide(
        cumulative_pv, 
        cumulative_volume, 
        out=np.zeros_like(cumulative_pv, dtype=float), # Output array for results
        where=cumulative_volume != 0 # Condition: Only divide where volume is not zero
    )
    
    # The gradient is calculated on the safely computed VWAP
    df['vwap_grad'] = df['vwap'].diff()

    # 7. Range Ratio (50)
    df['range_h_l'] = df['high'] - df['low']
    df['avg_range'] = df['range_h_l'].rolling(50).mean()
    df['range_ratio'] = df['range_h_l'] / df['avg_range']
    
    # --- Clean up NaNs from rolling/diff operations ---
    # The model cannot handle NaNs, so we drop all rows that couldn't be computed.
    df = df.dropna()
    
    return df

# --- MAIN PREDICTION FUNCTION ---
def get_live_regime(data_df):
    """
    Orchestrates feature calculation and prediction for the LATEST bar.
    
    Args:
        data_df (pd.DataFrame): OHLCV data + VWAP.
        
    Returns:
        int: 1 (Up), 2 (Down), 0 (Range). Returns 0 if data insufficient.
    """
    global rf_model, scaler

    if rf_model is None or scaler is None:
        # Try reloading if missing
        if not load_models():
            return 0 
    
    # Check Data Sufficiency
    # We need at least 50 bars for MA_Long, BB_Width, R2, Range_Ratio
    if len(data_df) < 52:
        logging.warning("Not enough data for regime features (need 50+ bars). Defaulting to Range.")
        return 0

    try:
        # 1. Compute Features on the whole window 
        # (Necessary because indicators rely on previous values)
        df_feat = compute_features(data_df)
        
        # 2. Extract only the feature columns
        df_feat_subset = df_feat[FEATURES]
        
        # 3. Get the latest row (The bar that just closed)
        latest_features = df_feat_subset.iloc[[-1]] # Keeps it as a DataFrame (1 row)
        
        # Check for NaNs (common at start of day)
        if latest_features.isnull().values.any():
            logging.warning("Latest features contain NaN. Defaulting to Range.")
            return 0

        # 4. Scale
        X_scaled = scaler.transform(latest_features)
        
        # 5. Predict
        # Prediction returns array like [1] or [-1] or [0]
        prediction_raw = rf_model.predict(X_scaled)[0]
        
        # 6. Map to Engine Logic
        final_regime = PREDICTION_MAP.get(prediction_raw, 0)
        
        return final_regime

    except Exception as e:
        logging.error(f"Regime detection failed: {e}")
        return 0