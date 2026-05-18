
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("fraud_model.pkl")

class Transaction(BaseModel):
    amount: float
    night_transaction: int
    international_transaction: int
    new_location: int
    unknown_device: int
    money_transfer: int
    new_beneficiary: int

@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}

@app.post("/predict")
def predict(data: Transaction):

    input_data = pd.DataFrame([data.dict()])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    return {
        "prediction": int(prediction),
        "fraud_probability": float(probability),
        "result": "Fraud Detected" if prediction == 1 else "Legitimate Transaction"
    }
