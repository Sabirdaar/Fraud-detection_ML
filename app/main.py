from fastapi import FastAPI , HTTPException
from pydantic import BaseModel,Field
from typing import List ,Literal
import joblib
import numpy as np
import logging
from fastapi.middleware.cors import CORSMiddleware



app =FastAPI()
#load models:
lr_model = joblib.load("models/logistic_model.pkl")
gb_model = joblib.load("models/boosting_model.pkl")
scaler = joblib.load("models/scaler.pkl")
config = joblib.load("models/config.pkl")

logging.basicConfig(level=logging.INFO)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get('/')

def home():
    return{'message: Furad Detection API is running'}


class TransactionInput(BaseModel):
    features: List[float] =Field(..., min_items=30, max_items=30)
    mode: Literal["aggressive", "balanced", "conservative"] # aggressive | balanced | conservative

    def validate_length(self):
        if len(self.features) != 30:
            raise  HTTPException(status_code=400, detail="Features must be length 30")

class PredictionOutput(BaseModel):
    fraud: bool
    lr_probability: float
    gb_probability: float
    mode: str

@app.post("/predict", response_model=PredictionOutput)
def predict(data: TransactionInput):

    features_array = np.array([data.features])
    # scale
    features_array[:, [0, 29]] = scaler.transform(features_array[:, [0, 29]])

    try:
        lr_prob = lr_model.predict_proba(features_array)[0][1]
        gb_prob = gb_model.predict_proba(features_array)[0][1]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    logging.info(f"mode={data.mode} lr={lr_prob:.3f} gb={gb_prob:.3f}")

    lr_threshold = config["lr_threshold"]
    gb_threshold = config["gb_threshold"]

    if data.mode == "aggressive":
        prediction = lr_prob >= lr_threshold

    elif data.mode == "balanced":
        prediction = lr_prob >= lr_threshold

    elif data.mode == "conservative":
        prediction = (lr_prob >= lr_threshold) and (gb_prob >= gb_threshold)

    else:
        raise HTTPException(status_code=400, detail="Invalid mode")

    return PredictionOutput(
        fraud=bool(prediction),
        lr_probability=float(lr_prob),
        gb_probability=float(gb_prob),
        mode=data.mode
    ) 
 
    

@app.get("/test-models")
def test_models():
    return {
        "lr_loaded": lr_model is not None,
        "gb_loaded": gb_model is not None,
        "scaler_loaded": scaler is not None
    }