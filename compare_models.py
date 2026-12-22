
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Same chronological split used in model comparison
train_end = int(len(df) * 0.64)
validation_end = int(len(df) * 0.80)

train_df = df.iloc[:train_end]
test_df = df.iloc[validation_end:]

X_train = train_df.drop("Class", axis=1)
y_train = train_df["Class"]

X_test = test_df.drop("Class", axis=1)
y_test = test_df["Class"]

# Calculate XGBoost class weight
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Define models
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

# Plot Precision-Recall curves
plt.figure(figsize=(9, 6))

for name, model in models.items():

    print("Training:", name)
    model.fit(X_train, y_train)

    # Get fraud probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    precision, recall, _ = precision_recall_curve(
        y_test, probabilities
    )

    ap = average_precision_score(y_test, probabilities)

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("model_pr_comparison.png", dpi=300)
plt.show()

print("\nPlot saved as model_pr_comparison.png")

