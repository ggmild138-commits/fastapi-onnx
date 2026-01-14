import os
import logging
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

# === Setup logging ===
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# === Load ONNX model dengan path aman ===
model_path = os.path.join(os.path.dirname(__file__), "model.onnx")
session = ort.InferenceSession(model_path)

class Features(BaseModel):
    data: List[float]

@app.post("/predict")
def predict(features: Features):
    try:
        # --- cek input model ---
        inp = session.get_inputs()[0]
        input_name = inp.name
        input_shape = inp.shape
        logger.info(f"[Model] Input name: {input_name}, shape: {input_shape}")

        # --- hitung jumlah data yang dibutuhkan ---
        dims = [d if isinstance(d, int) and d > 0 else 1 for d in input_shape]
        required_len = int(np.prod(dims[1:])) if len(dims) > 1 else int(np.prod(dims))

        if len(features.data) != required_len:
            logger.error(f"[Error] Expected {required_len} values, got {len(features.data)}")
            return {"prediction": [0.0, 0.0]}  # fallback

        # --- reshape sesuai model ---
        arr = np.array(features.data, dtype=np.float32).reshape(*dims)
        logger.info(f"[Request] reshaped to: {arr.shape}")

        # --- run inference ---
        inputs = {input_name: arr}
        outputs = session.run(None, inputs)

        out = np.squeeze(outputs[0])
        logger.info(f"[Output] {out}, shape: {out.shape}")

        # --- ambil skor ---
        if out.size >= 2:
            buy_score = float(out.flat[0])
            sell_score = float(out.flat[1])
        elif out.size == 1:
            buy_score = float(out)
            sell_score = float(out)
        else:
            buy_score, sell_score = 0.0, 0.0

        resp = {"prediction": [buy_score, sell_score]}
        logger.info(f"[Response] {resp}")
        return resp

    except Exception as e:
        logger.exception(f"[Error] Prediction failed: {str(e)}")
        return {"prediction": [0.0, 0.0]}  # fallback

# === Untuk tes lokal ===
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
