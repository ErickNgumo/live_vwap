import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime, timezone, timedelta
import os
from dotenv import load_dotenv
from math import floor

# --- LOCAL MODULES ---
# Ensure these files are in the same directory
from live_indicator_calc import calculate_vwap_sigma
from live_dukascopy_fetch import synchronize_dukascopy_volume
from live_regime_detector import get_live_regime

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("trading_bot.log"),
        logging.StreamHandler()
    ]
)

# ==============================================================================
# ⚙️ CONFIGURATION & PARAMETERS
# ==============================================================================
# Load environment variables from .env file
load_dotenv()
# MT5 Connection Settings (Replace with your Credentials)
MT5_LOGIN = int(os.getenv("MT5_LOGIN", 0))
MT5_PASSWORD = os.getenv("MT5_PASSWORD", "default_pass")
MT5_SERVER = os.getenv("MT5_SERVER", "default_server")

# Symbol & Timeframe
SYMBOL = "XAUUSDz"
TIMEFRAME = mt5.TIMEFRAME_M15
TIMEFRAME_MINUTES = 15 # Used for sleep timer

# Strategy Parameters (Must match Backtest)
PARAMS = {
    'entry_threshold': 1.25, # Sigma distance for entry
    'tp_target': 1.75,       # Sigma distance for TP
    'sl_distance': 0.25,     # Sigma offset for SL
}

# Risk Management
RISK_PER_TRADE = 0.01  # 1% risk
MAGIC_NUMBER = 101010
DEVIATION_POINTS = 20

# ==============================================================================
# 🏦 GLOBAL STATE MANAGEMENT
# ==============================================================================
# In a production env, use a database (SQLite) to persist this state on crash.
bot_state = {
    'in_position': False,
    'ticket': None,
    'direction': 0,      # 1 (Long), -1 (Short)
    'entry_price': 0.0,
    'entry_vwap': 0.0,
    'entry_sigma': 0.0,
    'sl_price': 0.0,
    'tp_price': 0.0
}

# ==============================================================================
# 🛠️ HELPER FUNCTIONS
# ==============================================================================

def connect_mt5():
    """Initializes connection to MT5."""
    if not mt5.initialize(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER):
        logging.error(f"❌ MT5 Init failed: {mt5.last_error()}")
        return False
    
    # Ensure symbol is available
    if not mt5.symbol_select(SYMBOL, True):
        logging.error(f"❌ Failed to select symbol {SYMBOL}")
        return False
        
    logging.info(f"✅ Connected to MT5: {mt5.terminal_info().name}")
    return True

def get_start_of_day_utc():
    """
    Returns the timestamp for 00:00:00 of the current broker server time.
    Crucial for Daily Anchored VWAP.
    """
    # Get last tick time to determine current server date
    last_tick = mt5.symbol_info_tick(SYMBOL)
    if last_tick is None:
        # Fallback to local time if market is closed/no tick
        now = datetime.now(timezone.utc)
    else:
        now = datetime.fromtimestamp(last_tick.time, tz=timezone.utc)
        
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return start_of_day

def fetch_data_with_buffer():
    """
    Fetches a larger buffer of data (last 500 bars) to ensure 
    the Regime Model has enough history for Moving Averages/R2,
    while allowing us to slice 'Today's Data' for VWAP.
    """
    # 1. Fetch last 500 bars (approx 5 days of M15 data)
    # This ensures we always have >50 bars even at 00:01 AM.
    count = 500 
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, count)
    
    if rates is None or len(rates) == 0:
        logging.warning("⚠️ No data fetched from MT5.")
        return pd.DataFrame(), pd.DataFrame()
        
    df_buffer = pd.DataFrame(rates)
    df_buffer['time'] = pd.to_datetime(df_buffer['time'], unit='s', utc=True)
    
    # Filter only closed bars (exclude the current forming bar)
    df_buffer = df_buffer.iloc[:-1]
    
    # 2. Identify "Start of Day" for VWAP Anchoring
    start_of_day = get_start_of_day_utc()
    
    # 3. Create the "Today Slice" (Mask)
    # We don't drop the old data; we just identify where today starts.
    # We will compute VWAP *only* on the rows where time >= start_of_day
    mask_today = df_buffer['time'] >= start_of_day
    
    # If today just started and we have no closed bars yet, return empty
    if not mask_today.any():
         return df_buffer, pd.DataFrame()
         
    return df_buffer, mask_today

def calculate_lot_size(entry_price, sl_price, risk_pct):
    """
    PHASE 3.2: Dynamic Lot Sizing based on Account Equity and Stop Distance.
    """
    account_info = mt5.account_info()
    if account_info is None:
        return 0.0
        
    balance = account_info.equity
    risk_amount = balance * risk_pct
    
    symbol_info = mt5.symbol_info(SYMBOL)
    if not symbol_info:
        return 0.0
    #fetch tick size and value
    tick_size  = symbol_info.trade_tick_size
    tick_value = symbol_info.trade_tick_value_loss
    
    dist_price = abs(entry_price - sl_price)
    
    if dist_price == 0:
        return 0.0
    if tick_size <= 0 or tick_value <= 0:
        return 0.0
    #Calculate the number of ticks in the stop distance
    ticks = dist_price / tick_size
    #Calculate the loss in a standard lot
    loss_per_lot = ticks * tick_value
    #size the lot to lose the risk amount
    lot_size = risk_amount / loss_per_lot    
    
    # Round to allowed step
    step = symbol_info.volume_step
    min_lot = symbol_info.volume_min
    max_lot = symbol_info.volume_max
    
    lots = floor(lot_size / step) * step
    return max(min_lot, min(lots, max_lot))

def close_position(ticket, comment="Exit Signal"):
    """Closes an open position by ticket."""
    pos = mt5.positions_get(ticket=ticket)
    if not pos:
        logging.info(f"Position {ticket} not found (already closed?).")
        return True
        
    pos = pos[0]
    tick = mt5.symbol_info_tick(SYMBOL)
    price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    type_close = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": ticket,
        "symbol": SYMBOL,
        "volume": pos.volume,
        "type": type_close,
        "price": price,
        "deviation": DEVIATION_POINTS,
        "magic": MAGIC_NUMBER,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    
    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logging.error(f"❌ Close failed: {result.comment}")
        return False
        
    logging.info(f"✅ Closed Position {ticket}: {result.comment}")
    return True

# ==============================================================================
# 🚀 MAIN EXECUTION LOGIC
# ==============================================================================

def process_latest_bar():
    """
    Refined Main Loop:
    - Uses 'df_buffer' (History) for Regime Model.
    - Uses 'df_today' (Subset) for VWAP Calculation.
    """
    global bot_state
    
    # 1. Fetch Buffer (History) and Today's Mask
    df_buffer, mask_today = fetch_data_with_buffer()
    
    if df_buffer.empty:
        return

    # 2. Slice "Today's Data" for VWAP Calculation
    # We prefer to work on a view or copy to keep logic clean
    df_today = df_buffer.loc[mask_today].copy()
    
    # If today has < 4 bars, we might not have a valid Sigma yet, 
    # BUT we can still let the process run as 'nan' handles safely.
    
    # 3. Sync Volume (Only strictly needed for Today's VWAP)
    # We save API calls by only syncing the relevant slice
    df_today = synchronize_dukascopy_volume(df_today, SYMBOL)
    
    # 4. Calculate Indicators (VWAP & Sigma) ONLY on df_today
    vwap, sigma = calculate_vwap_sigma(
        df_today['high'].values, 
        df_today['low'].values, 
        df_today['close'].values, 
        df_today['volume'].values
    )
    
    # 5. Inject VWAP/Sigma back into the Main Buffer
    # We initialize the columns with NaN
    df_buffer['VWAP'] = np.nan
    df_buffer['sigma'] = np.nan
    
    # We fill in ONLY the rows that correspond to today
    df_buffer.loc[mask_today, 'VWAP'] = vwap
    df_buffer.loc[mask_today, 'sigma'] = sigma
    
    # 5b. Ensure df_buffer has a 'volume' column for Regime Detection
    # For historical bars (before today), use tick_volume as a proxy
    # For today's bars, use the synchronized Dukascopy volume from df_today
    if 'volume' not in df_buffer.columns:
        df_buffer['volume'] = df_buffer['tick_volume'].astype(float)
    
    # Update today's rows with the synchronized Dukascopy volume
    df_buffer.loc[mask_today, 'volume'] = df_today['volume'].values
    
    # 6. Detect Regime (Using Full Buffer)
    # The model can now see previous 500 bars for MA_Slope/R2,
    # and sees the computed VWAP for today's bars.
    regime = get_live_regime(df_buffer)
    
    # 7. Get Latest Bar Data (for Strategy Logic)
    latest = df_buffer.iloc[-1]
    
    # Safety Check: If VWAP is NaN (e.g. very first bar of day), skip
    if pd.isna(latest['VWAP']) or pd.isna(latest['sigma']):
        logging.info("⏳ Waiting for valid VWAP/Sigma (First bars of day)...")
        return
    
    current_dist = (latest['close'] - latest['VWAP']) / latest['sigma']
    logging.info(f"📊 Bar Closed: {latest['time']} | Price: {latest['close']} | VWAP: {latest['VWAP']:.4f} | Sigma: {latest['sigma']:.4f} | Regime: {regime}")

    # --- POSITION MANAGEMENT (EXIT LOGIC) ---
    if bot_state['in_position']:
        # Check if trade still exists in MT5 (it might have hit SL/TP on broker side)
        open_positions = mt5.positions_get(ticket=bot_state['ticket'])
        if not open_positions:
            logging.info("ℹ️ Position closed by broker (SL/TP hit). Resetting state.")
            bot_state['in_position'] = False
            bot_state['ticket'] = None
            return

        # Check Strategy Exit (Dynamic TP check if not set on broker)
        # Note: In this implementation, we set Hard SL/TP on entry (see below).
        # But we double check logic here if we need early exit.
        pass 

    # --- ENTRY LOGIC ---
    elif not bot_state['in_position']:
        
        signal = 0 # 0: None, 1: Long, -1: Short
        sl_price = 0.0
        tp_price = 0.0
        
        # Trend Up (Regime 1) -> Pullback Long
        if regime == 1:
            if 0 <= current_dist <= PARAMS['entry_threshold']:
                signal = 1
                # Calc TP/SL relative to Entry VWAP (Current Bar VWAP)
                # SL: VWAP + (thresh - sl_dist)*sigma  [Below VWAP]
                sl_norm = PARAMS['entry_threshold'] - PARAMS['sl_distance']
                # Note: Trend Up, SL is BELOW VWAP. 
                # Formula: VWAP - (Distance * Sigma) ? 
                # Let's check Script 1 logic: 
                # pos_stop_price = vwap + (sl_normalized_distance * sigma)
                # where sl_normalized = entry_thresh - sl_distance.
                # If entry_thresh=1.25, sl_dist=0.25 -> norm=1.0. 
                # Stop is at VWAP + 1.0*Sigma. 
                # Wait, for LONG, if price is at VWAP+1.25, and stop is at VWAP+1.0, 
                # that is a very tight stop below price, but above VWAP.
                # Correct Logic for Pullback Long: 
                # We buy at +1.25 sigma. We want stop TIGHTER? 
                # Using Script 1 logic strictly:
                sl_factor = (PARAMS['entry_threshold'] - PARAMS['sl_distance'])
                sl_price = latest['VWAP'] + (sl_factor * latest['sigma'])
                
                # TP: VWAP + (Target * Sigma)
                tp_price = latest['VWAP'] + (PARAMS['tp_target'] * latest['sigma'])

        # Trend Down (Regime -1) -> Pullback Short
        elif regime == -1:
            if -PARAMS['entry_threshold'] <= current_dist <= 0:
                signal = -1
                # Script 1 Logic for Short:
                sl_factor = -PARAMS['entry_threshold'] + PARAMS['sl_distance']
                sl_price = latest['VWAP'] + (sl_factor * latest['sigma'])
                
                tp_price = latest['VWAP'] - (PARAMS['tp_target'] * latest['sigma'])

        # --- EXECUTE TRADE ---
        if signal != 0:
            signal = -signal #inverted the signal if buy we now sell, if sell we now buy
            sl_price, tp_price = tp_price, sl_price
            lot_size = calculate_lot_size(latest['close'], sl_price, RISK_PER_TRADE)
            
            if lot_size > 0:
                # Send Order
                order_type = mt5.ORDER_TYPE_BUY if signal == 1 else mt5.ORDER_TYPE_SELL
                price = mt5.symbol_info_tick(SYMBOL).ask if signal == 1 else mt5.symbol_info_tick(SYMBOL).bid
                
                request = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": SYMBOL,
                    "volume": lot_size,
                    "type": order_type,
                    "price": price,
                    "sl": sl_price,
                    "tp": tp_price,
                    "deviation": DEVIATION_POINTS,
                    "magic": MAGIC_NUMBER,
                    "comment": f"Trend_Regime_{regime}",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }
                
                res = mt5.order_send(request)
                if res.retcode == mt5.TRADE_RETCODE_DONE:
                    logging.info(f"🚀 ENTERED TRADE ({signal}): Ticket {res.order} | Lots {lot_size}")
                    bot_state['in_position'] = True
                    bot_state['ticket'] = res.order
                    bot_state['direction'] = signal
                    bot_state['entry_vwap'] = latest['VWAP']
                    bot_state['entry_sigma'] = latest['sigma']
                else:
                    logging.error(f"❌ Order Failed: {res.comment}")
            else:
                logging.warning("⚠️ Lot size calculated as 0. Check Risk/Balance.")

def run_bot():
    """Main loop."""
    if not connect_mt5():
        return

    logging.info(f"🤖 Bot Started. Symbol: {SYMBOL}, Timeframe: {TIMEFRAME_MINUTES}m")
    logging.info("Waiting for next bar close...")
    
    # Simple polling loop
    last_processed_bar_time = None
    
    while True:
        try:
            # Check most recent bar time
            last_bar_time = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 1)[0]['time']
            
            # If we haven't processed this bar yet
            if last_bar_time != last_processed_bar_time:
                # Wait a few seconds to ensure data propagation
                time.sleep(2) 
                process_latest_bar()
                last_processed_bar_time = last_bar_time
            
            # Sleep to save CPU (check every 10 seconds)
            time.sleep(10)
            
        except KeyboardInterrupt:
            logging.info("🛑 Bot stopped by user.")
            mt5.shutdown()
            break
        except Exception as e:
            logging.error(f"🔥 Critical Error: {e}")
            time.sleep(60)

if __name__ == "__main__":
    run_bot()