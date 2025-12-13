import zmq
import lzma
import joblib
import io
import logging
import numpy as np

MODEL_PATH = r"C:\Users\Ngumo\Regime_detection\random_forest_max_compressed.xz"
SCALER_PATH = r"C:\Users\Ngumo\Regime_detection\models\scaler.pkl"

FEATURES = ['rsi', 'ma_slope', 'adx', 'bb_width', 'r2', 'vwap_grad', 'range_ratio']

PREDICTION_MAP = {
    1: 1,
    -1: 2,
    0: 0
}

logging.basicConfig(level=logging.INFO)

# ------------------ LOAD ONCE ------------------

def load_lzma_model(path):
    logging.info("🔁 Loading regime model (ONCE)")
    with lzma.open(path, "rb") as f:
        model = joblib.load(io.BytesIO(f.read()))
    return model

rf_model = load_lzma_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

logging.info("✅ Regime model loaded and resident in memory")

# ------------------ ZMQ SERVER ------------------

context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://127.0.0.1:5555")

logging.info("🧠 Regime Server running on port 5555")

while True:
    try:
        data = socket.recv_pyobj()

        X = np.array(data, dtype=np.float64).reshape(1, -1)
        X_scaled = scaler.transform(X)

        pred_raw = rf_model.predict(X_scaled)[0]
        regime = PREDICTION_MAP.get(pred_raw, 0)

        socket.send_pyobj(regime)

    except Exception as e:
        logging.error(f"❌ Regime server error: {e}")
        socket.send_pyobj(0)
