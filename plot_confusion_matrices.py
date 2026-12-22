
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import xgboost as xgb

# Load dataset and previously saved comparison results
df = pd.read_csv("data/raw/creditcard.csv")
results = pd.read_csv("model_comparison.csv")

# Recreate the same chronological split
train_end = int(len(df) * 0.64)
validation_end = int(len(df) * 0.80)

train_df = df.iloc[:train_end]
test_df = df.iloc[validation_end:]

X_train = train_df.drop("Class", axis=1)
y_train = train_df["Class"]

X_test = test_df.drop("Class", axis=1)
y_test = test_df["Class"]

# XGBoost class weight
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Define the same models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# Create three confusion matrix plots
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, model) in zip(axes, models.items()):

    print("Training:", name)
    model.fit(X_train, y_train)

    # Get the threshold selected earlier on validation data
    threshold = results.loc[
        results["Model"] == name, "Threshold"
    ].iloc[0]

    # Predict fraud probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Apply the selected threshold
    predictions = (probabilities >= threshold).astype(int)

    # Calculate confusion matrix
    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    # Display confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Fraud"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(f"{name}\nThreshold = {threshold:.2f}")

plt.suptitle("Confusion Matrix Comparison", fontsize=16)
plt.tight_layout()

plt.savefig("confusion_matrix_comparison.png", dpi=300)
plt.show()

print("\nPlot saved as confusion_matrix_comparison.png")
