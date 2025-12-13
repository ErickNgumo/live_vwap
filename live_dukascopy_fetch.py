import pandas as pd
from datetime import datetime, timedelta
import dukascopy_python
from dukascopy_python.instruments import (
    INSTRUMENT_IDX_EUROPE_E_DAAX,
    INSTRUMENT_IDX_AMERICA_E_NQ_100,
    INSTRUMENT_FX_METALS_XAU_USD,
    INSTRUMENT_CMD_ENERGY_E_BRENT,
    INSTRUMENT_FX_MAJORS_USD_JPY,
    INSTRUMENT_FX_MAJORS_EUR_USD, # Added a common FX pair
)
from dukascopy_python import INTERVAL_MIN_15, OFFER_SIDE_BID
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- CONFIGURATION (MUST match the symbol used in live_execution_engine.py) ---
# NOTE: This map must contain the specific symbol you are trading in MT5
DUKASCOPY_INSTRUMENT_MAP = {
    "DE30z": INSTRUMENT_IDX_EUROPE_E_DAAX,
    "USTECz": INSTRUMENT_IDX_AMERICA_E_NQ_100,
    "XAUUSDz": INSTRUMENT_FX_METALS_XAU_USD,
    "USOILz": INSTRUMENT_CMD_ENERGY_E_BRENT,
    "USDJPYz": INSTRUMENT_FX_MAJORS_USD_JPY,
    "EURUSDz": INSTRUMENT_FX_MAJORS_EUR_USD,
}
DUKASCOPY_INTERVAL = INTERVAL_MIN_15


def get_dukascopy_instrument(mt5_symbol: str):
    """Maps the MT5 symbol string to the required Dukascopy instrument object."""
    instrument = DUKASCOPY_INSTRUMENT_MAP.get(mt5_symbol)
    if instrument is None:
        logging.error(f"Symbol {mt5_symbol} not found in Dukascopy map.")
    return instrument


def fetch_dukascopy_volume_for_day(symbol: str, start_time: datetime, end_time: datetime = None) -> pd.DataFrame:
    """
    Fetches the 15-minute volume data from Dukascopy for a given period.
    
    Args:
        symbol (str): The MT5 symbol (e.g., 'GER40').
        start_time (datetime): The start of the period (e.g., today at 00:00 UTC).
        end_time (datetime, optional): The end of the period (default is now).
        
    Returns:
        pd.DataFrame: A DataFrame with the 'timestamp' index and 'volume' column.
    """
    instrument = get_dukascopy_instrument(symbol)
    if instrument is None:
        return pd.DataFrame()

    if end_time is None:
        end_time = datetime.utcnow() + timedelta(minutes=1) # Ensure we capture the current bar
    
    try:
        # Use fetch() to get the static, aggregated data for simplicity, 
        # as we are querying for the volume of a CLOSED bar.
        df_duka = dukascopy_python.fetch(
            instrument=instrument,
            interval=DUKASCOPY_INTERVAL,
            start=start_time,
            end=end_time,
            offer_side=OFFER_SIDE_BID,
            max_retries=3
        )
        
        # Ensure the timestamp is the index and in UTC (as is standard for dukascopy-python)
        if 'volume' in df_duka.columns:
            df_duka = df_duka[['volume']]
            df_duka.index.name = 'time'
            return df_duka
        else:
            logging.warning(f"Dukascopy data for {symbol} is missing the 'volume' column.")
            return pd.DataFrame()

    except Exception as e:
        logging.error(f"Error fetching Dukascopy volume for {symbol}: {e}")
        return pd.DataFrame()


def synchronize_dukascopy_volume(df_mt5: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Fetches the entire day's Dukascopy volume data and merges it with the 
    MT5 price data, overwriting the MT5 volume column.
    """
    if df_mt5.empty:
        # Return empty if MT5 data is empty
        return df_mt5
        
    # Determine the start and end time of the MT5 data
    start_time = df_mt5['time'].iloc[0].to_pydatetime()
    end_time = df_mt5['time'].iloc[-1].to_pydatetime()
    
    # 1. Fetch volume for the required period
    df_duka_volume = fetch_dukascopy_volume_for_day(symbol, start_time, end_time)
    
    if df_duka_volume.empty:
        # Fallback: If Dukascopy fails, use MT5's tick_volume as a proxy
        logging.warning("Dukascopy volume fetch failed. Using MT5 'tick_volume' as proxy.")
        # Ensure 'volume' column exists and contains the proxy data
        df_mt5['volume'] = df_mt5['tick_volume'].astype(float) # Ensure type consistency
        return df_mt5

    # 2. Merge the two DataFrames on the 'time' index/column
    
    # Use 'time' as the common column for merging (non-index merge is safer)
    # RENAME the Dukascopy 'volume' column to avoid conflict during merge
    df_duka_volume = df_duka_volume.reset_index().rename(columns={'volume': 'dukas_volume'})
    
    # Ensure time columns are correctly formatted for merge
    # df_duka_volume['time'] is already datetime; df_mt5['time'] is already datetime.
    
    # Left merge to keep ALL MT5 bars, even if Dukascopy is missing a bar
    df_merged = pd.merge(df_mt5, df_duka_volume[['time', 'dukas_volume']], on='time', how='left')
    
    # 3. Final Volume Assignment
    # Overwrite the MT5 'volume' column with the synchronized Dukascopy volume.
    # Use fillna() to safely use MT5's tick_volume ONLY for bars where Dukascopy was missing.
    df_merged['volume'] = df_merged['dukas_volume'].fillna(df_merged['tick_volume'])
    
    # Crucial cleanup: Drop the temporary Dukascopy volume column
    df_final = df_merged.drop(columns=['dukas_volume'], errors='ignore')
    
    # Ensure the final 'volume' column is numeric for Numba/VWAP calculation
    df_final['volume'] = df_final['volume'].astype(float)
    
    logging.info(f"Synchronized volume for {len(df_final)} bars. Using Dukascopy volume.")
    return df_final