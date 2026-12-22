
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Recreate the same chronological training split
train_end = int(len(df) * 0.64)

train_df = df.iloc[:train_end]

X_train = train_df.drop("Class", axis=1)
y_train = train_df["Class"]

# Create Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

# Train the model
print("Training Logistic Regression...")
model.fit(X_train, y_train)

print("Training completed.")

# Retrieve the threshold selected during model comparison
results = pd.read_csv("model_comparison.csv")

threshold = results.loc[
    results["Model"] == "Logistic Regression",
    "Threshold"
].iloc[0]

# Save model and threshold together
model_bundle = {
    "model": model,
    "threshold": float(threshold),
    "features": list(X_train.columns)
}

joblib.dump(model_bundle, "fraud_model.joblib")

print("\nModel saved successfully!")
print("File: fraud_model.joblib")
print("Threshold:", threshold)

