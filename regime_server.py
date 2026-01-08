import zmq
import joblib
import logging
import numpy as np

# Path to your pruned Random Forest model
MODEL_PATH = 'pruned_regime_rf.joblib'

logging.basicConfig(level=logging.INFO)

# ------------------ LOAD MODEL ------------------

def load_optimized_model(path):
    logging.info(f"🔁 Loading optimized regime model: {path}")
    return joblib.load(path)

rf_model = load_optimized_model(MODEL_PATH)

logging.info("✅ Random Forest Model loaded and ready")

# ------------------ ZMQ SERVER ------------------

context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://127.0.0.1:5555")

logging.info("🧠 Regime Server running on port 5555")

while True:
    try:
        data = socket.recv_pyobj()

        # Convert to numpy array (float32 to match training)
        X = np.array(data, dtype=np.float32).reshape(1, -1)
        
        # PREDICT WITHOUT SCALING (Random Forest doesn't need it!)
        pred_raw = rf_model.predict(X)[0]
        
        # Map to regime labels for logging
        regime_map = {0: 'range', 1: 'trend_up', -1: 'trend_down'}
        regime_name = regime_map.get(pred_raw, 'unknown')
        
        logging.info(f"📈 Predicted regime: {regime_name} ({pred_raw})")
        
        # Send back the numeric prediction
        socket.send_pyobj(int(pred_raw))

    except Exception as e:
        logging.error(f"❌ Regime server error: {e}")
        # Send 0 (range) as safe default on error
        socket.send_pyobj(0)