
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib

# Create FastAPI application
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting fraudulent credit card transactions",
    version="1.0"
)

# Load the saved model
bundle = joblib.load("fraud_model.joblib")

model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]


# Define the expected transaction input
class Transaction(BaseModel):
    data: dict[str, float]


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Credit Card Fraud Detection API is running"
    }


# Fraud prediction endpoint
@app.post("/predict")
def predict(transaction: Transaction):

    # Check for missing features
    missing_features = set(features) - set(transaction.data)

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {list(missing_features)}"
        )

    # Check for unexpected features
    extra_features = set(transaction.data) - set(features)

    if extra_features:
        raise HTTPException(
            status_code=400,
            detail=f"Unexpected features: {list(extra_features)}"
        )

    # Arrange input features in the correct order
    input_data = pd.DataFrame(
        [transaction.data],
        columns=features
    )

    # Predict fraud probability
    probability = float(model.predict_proba(input_data)[0][1])

    # Apply saved threshold
    prediction = int(probability >= threshold)

    # Return result
    return {
        "fraud_probability": round(probability, 4),
        "threshold": threshold,
        "prediction": "FRAUD" if prediction == 1 else "LEGITIMATE"
    }
print("REGISTERED FASTAPI ROUTES:")
for route in app.routes:
    print(route.path, route.methods)