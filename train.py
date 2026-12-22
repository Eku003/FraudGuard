
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    precision_recall_curve,
    auc,
    precision_score,
    recall_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/creditcard.csv")

print("Dataset loaded successfully.")
print("Total rows:", len(df))


# ==========================================
# 2. CHRONOLOGICAL TRAIN-VALIDATION-TEST SPLIT
# ==========================================

train_end = int(len(df) * 0.64)
validation_end = int(len(df) * 0.80)

train_df = df.iloc[:train_end]
validation_df = df.iloc[train_end:validation_end]
test_df = df.iloc[validation_end:]

X_train = train_df.drop("Class", axis=1)
y_train = train_df["Class"]

X_val = validation_df.drop("Class", axis=1)
y_val = validation_df["Class"]

X_test = test_df.drop("Class", axis=1)
y_test = test_df["Class"]

print("\nDataset Split:")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))


# ==========================================
# 3. HANDLE CLASS IMBALANCE
# ==========================================

scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

print("\nScale Positive Weight:", scale_weight)


# ==========================================
# 4. CREATE XGBOOST MODEL
# ==========================================

model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=scale_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("Training completed.")


# ==========================================
# 6. VALIDATION PREDICTIONS
# ==========================================

y_val_prob = model.predict_proba(X_val)[:, 1]


# ==========================================
# 7. FIND BEST THRESHOLD USING VALIDATION SET
# ==========================================

best_threshold = None
minimum_cost = float("inf")

for threshold in np.arange(0.01, 1.00, 0.01):

    y_val_pred = (y_val_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_val_pred,
        labels=[0, 1]
    ).ravel()

    total_cost = (50 * fn) + fp

    if total_cost < minimum_cost:
        minimum_cost = total_cost
        best_threshold = threshold

print("\nThreshold Optimization:")
print("Best Threshold:", round(best_threshold, 2))
print("Minimum Validation Cost:", minimum_cost)


# ==========================================
# 8. FINAL TEST PREDICTIONS
# ==========================================

y_test_prob = model.predict_proba(X_test)[:, 1]

y_test_pred = (y_test_prob >= best_threshold).astype(int)


# ==========================================
# 9. FINAL MODEL EVALUATION
# ==========================================

print("\n========== FINAL TEST RESULTS ==========")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_test_pred,
    labels=[0, 1]
).ravel()

print("True Positives:", tp)
print("False Positives:", fp)
print("True Negatives:", tn)
print("False Negatives:", fn)


# ==========================================
# 10. AVERAGE PRECISION AND PR-AUC
# ==========================================

ap = average_precision_score(y_test, y_test_prob)

precision, recall, thresholds = precision_recall_curve(
    y_test,
    y_test_prob
)

pr_auc = auc(recall, precision)

print("\nAverage Precision (AP):", ap)
print("PR-AUC:", pr_auc)


# ==========================================
# 11. FINAL TEST BUSINESS COST
# ==========================================

test_cost = (50 * fn) + fp

print("\n========== BUSINESS COST ==========")
print("Assumed FN Cost: 50")
print("Assumed FP Cost: 1")
print("Total Test Cost:", test_cost)


# ==========================================
# 12. PRECISION-RECALL CURVE
# ==========================================

plt.figure(figsize=(8, 6))

plt.plot(recall, precision)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - XGBoost")

plt.grid(True)
plt.savefig("precision_recall_curve.png")
plt.show()

# Compare default and optimized thresholds on test data

default_pred = (y_test_prob >= 0.5).astype(int)

tn_d, fp_d, fn_d, tp_d = confusion_matrix(
    y_test,
    default_pred
).ravel()

default_cost = 50 * fn_d + fp_d

print("\n========== THRESHOLD COMPARISON ==========")
print("Default Threshold (0.5) Cost:", default_cost)
print("Optimized Threshold:", round(best_threshold, 2))
print("Optimized Threshold Cost:", test_cost)
print("Cost Reduction:", default_cost - test_cost)