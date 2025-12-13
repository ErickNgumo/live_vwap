import zmq
import logging

logging.basicConfig(level=logging.INFO)

context = zmq.Context.instance()
socket = context.socket(zmq.REQ)
socket.connect("tcp://127.0.0.1:5555")

def get_regime_from_server(feature_row):
    """
    feature_row: list or np.array of 7 features in correct order
    """
    try:
        socket.send_pyobj(feature_row)
        regime = socket.recv_pyobj()
        return regime
    except Exception as e:
        logging.error(f"❌ Regime request failed: {e}")
        return 0
