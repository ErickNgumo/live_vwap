import zmq
import joblib
import logging
import numpy as np

# Path to your NEW pruned model (the .joblib file)
MODEL_PATH = 'pruned_regime_rf.joblib'
# Keep the scaler if you want to keep the feature distribution consistent
SCALER_PATH = 'scaler.pkl'

logging.basicConfig(level=logging.INFO)

# ------------------ LOAD ONCE ------------------

def load_optimized_model(path):
    logging.info(f"🔁 Loading optimized regime model: {path}")
    # Direct loading is much faster and RAM-efficient now
    return joblib.load(path)

rf_model = load_optimized_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

logging.info("✅ Clean, Pruned Model is now resident in memory")

# ------------------ ZMQ SERVER ------------------

context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://127.0.0.1:5555")

logging.info("🧠 Regime Server running on port 5555")

while True:
    try:
        data = socket.recv_pyobj()

        # Convert to numpy array
        X = np.array(data, dtype=np.float32).reshape(1, -1)
        
        # Scaling (Only if you used scaling for the RF during training)
        X_scaled = scaler.transform(X)

        # Prediction
        pred_raw = rf_model.predict(X_scaled)[0]
        
        # Mapping remains the same
        socket.send_pyobj(int(pred_raw))

    except Exception as e:
        logging.error(f"❌ Regime server error: {e}")
        socket.send_pyobj(0)