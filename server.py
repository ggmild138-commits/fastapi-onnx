from fastapi import FastAPI
from pydantic import BaseModel
import onnxruntime as ort
import numpy as np
from typing import List

app = FastAPI()

# === Load ONNX model ===
session = ort.InferenceSession("model.onnx")

class Features(BaseModel):
    data: List[float]

@app.post("/predict")
def predict(features: Features):
    try:
        # --- cek shape input model ---
        inp = session.get_inputs()[0]
        input_name = inp.name
        input_shape = inp.shape
        print(f"[Model] Input name: {input_name}, shape: {input_shape}")

        # --- hitung jumlah data yang dibutuhkan ---
        dims = [d if isinstance(d, int) and d > 0 else 1 for d in input_shape]
        required_len = int(np.prod(dims[1:])) if len(dims) > 1 else int(np.prod(dims))

        if len(features.data) != required_len:
            print(f"[Error] Expected {required_len} values, got {len(features.data)}")
            # fallback: balas prediksi default supaya EA tidak error
            return {"prediction": [0.0, 0.0]}

        # --- reshape sesuai model ---
        arr = np.array(features.data, dtype=np.float32).reshape(*dims)
        print(f"[Request] reshaped to: {arr.shape}")

        # --- run inference ---
        inputs = {input_name: arr}
        outputs = session.run(None, inputs)

        out = np.squeeze(outputs[0])
        print(f"[Output] {out}, shape: {out.shape}")

        # --- ambil dua skor ---
        if out.size >= 2:
            buy_score = float(out.flat[0])
            sell_score = float(out.flat[1])
        elif out.size == 1:
            buy_score = float(out)
            sell_score = float(out)
        else:
            buy_score, sell_score = 0.0, 0.0

        resp = {"prediction": [buy_score, sell_score]}
        print(f"[Response] {resp}")
        return resp

    except Exception as e:
        print(f"[Error] Prediction failed: {str(e)}")
        # fallback supaya EA tetap bisa parsing
        return {"prediction": [0.0, 0.0]}
