from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / 'models' / 'model.pkl'

app = FastAPI()

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise RuntimeError(f"Model file not found at {MODEL_PATH}")
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")


class TextInput(BaseModel):
    text: str

@app.post("/predict")
def predict(input_data: TextInput):
    try:
        prediction = model.predict([input_data.text])[0]
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
