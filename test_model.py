
import pandas as pd
import joblib

# Load the saved model
bundle = joblib.load("fraud_model.joblib")

model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]

print("Model loaded successfully!")
print("Decision threshold:", threshold)

# Load test dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Recreate the test split
validation_end = int(len(df) * 0.80)
test_df = df.iloc[validation_end:]

X_test = test_df[features]
y_test = test_df["Class"]

# Select one legitimate and one fraudulent transaction
legitimate_index = y_test[y_test == 0].index[0]
fraud_index = y_test[y_test == 1].index[0]

samples = {
    "Legitimate Transaction": X_test.loc[[legitimate_index]],
    "Fraudulent Transaction": X_test.loc[[fraud_index]]
}

# Make predictions
for name, transaction in samples.items():

    probability = model.predict_proba(transaction)[0][1]

    prediction = int(probability >= threshold)

    print("\n------------------------------")
    print(name)
    print("Fraud Probability:", round(probability, 4))

    if prediction == 1:
        print("Prediction: FRAUD")
    else:
        print("Prediction: LEGITIMATE")
