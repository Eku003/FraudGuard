from functools import lru_cache

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score


@st.cache_data
def load_dataset(path="data/raw/creditcard.csv"):
    """Load the reference dataset once per Streamlit cache."""
    return pd.read_csv(path)


@st.cache_resource
def load_model_bundle(path="fraud_model.joblib"):
    """Load the trusted locally-created model bundle once."""
    return joblib.load(path)


@st.cache_data
def get_validation_predictions():
    """
    Return labels and probabilities for the validation split.
    The saved model was trained on the first 64% of the chronological data.
    """
    df = load_dataset()
    bundle = load_model_bundle()
    features = bundle["features"]

    train_end = int(len(df) * 0.64)
    validation_end = int(len(df) * 0.80)
    validation_df = df.iloc[train_end:validation_end]

    X_val = validation_df[features]
    y_val = validation_df["Class"].to_numpy()
    probabilities = bundle["model"].predict_proba(X_val)[:, 1]
    return y_val, probabilities


@st.cache_data
def get_test_metrics():
    """Evaluate the saved model on the final 20% chronological test split."""
    df = load_dataset()
    bundle = load_model_bundle()
    features = bundle["features"]
    threshold = float(bundle["threshold"])

    test_start = int(len(df) * 0.80)
    test_df = df.iloc[test_start:]

    X_test = test_df[features]
    y_test = test_df["Class"].to_numpy()
    probabilities = bundle["model"].predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "threshold": threshold,
    }


def create_confusion_matrix(metrics):
    """Create a confusion matrix figure for the test-set metrics."""
    matrix = [
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]],
    ]

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion Matrix — Held-out Test Set")
    fig.tight_layout()
    return fig
