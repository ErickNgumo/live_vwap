import pandas as pd
import numpy as np
import ta
from numba import jit
import logging

from regime_client import get_regime_from_server

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Feature list (must match training order EXACTLY)
FEATURES = [
    'rsi',
    'ma_slope',
    'adx',
    'bb_width',
    'r2',
    'vwap_grad',
    'range_ratio'
]

# ===================== NUMBA R² =====================

@jit(nopython=True)
def _rolling_r2_core(values, window):
    n = len(values)
    result = np.full(n, np.nan)
    x = np.arange(window, dtype=np.float64)
    x_centered = x - x.mean()
    x_ss = np.sum(x_centered ** 2)

    for i in range(window, n):
        y = values[i - window:i]
        y_centered = y - y.mean()
        y_ss = np.sum(y_centered ** 2)
        if y_ss == 0:
            result[i] = 0.0
            continue
        r = np.sum(x_centered * y_centered) / np.sqrt(x_ss * y_ss)
        result[i] = r * r

    return result


def rolling_r2_numba(series, window=50):
    return pd.Series(
        _rolling_r2_core(series.values.astype(np.float64), window),
        index=series.index
    )

# ===================== FEATURES =====================

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()  # 🔒 prevent mutation

    df['rsi'] = ta.momentum.RSIIndicator(df['close'], 14).rsi()

    df['ma_long'] = df['close'].rolling(50).mean()
    df['ma_slope'] = df['ma_long'].diff(10)

    df['adx'] = ta.trend.ADXIndicator(
        df['high'], df['low'], df['close'], 14
    ).adx()

    bb = ta.volatility.BollingerBands(df['close'], 50, 2)
    df['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / df['close']

    df['r2'] = rolling_r2_numba(df['close'], 50)

    pv = (df['close'] * df['volume']).cumsum()
    vol = df['volume'].cumsum()
    df['vwap'] = np.divide(pv, vol, out=np.zeros_like(pv), where=vol != 0)

    df['vwap_grad'] = df['vwap'].diff()

    rng = df['high'] - df['low']
    df['range_ratio'] = rng / rng.rolling(50).mean()

    return df.dropna()

# ===================== INFERENCE =====================

# ... (Keep your R2 and Feature computation functions as they are) ...

def get_live_regime(data_df: pd.DataFrame) -> int:
    if len(data_df) < 52: # Increased slightly to ensure rolling windows are full
        return 0

    try:
        df_feat = compute_features(data_df)
        if df_feat.empty:
            return 0
            
        # Select the latest row and convert to float32 list
        latest = df_feat[FEATURES].iloc[-1].astype(np.float32)

        if latest.isnull().any():
            logging.warning("NaN in regime features — defaulting to 0")
            return 0

        # Send to server
        return get_regime_from_server(latest.values.tolist())
        
    except Exception as e:
        logging.error(f"Regime inference failed: {e}")
        return 0