
from functools import lru_cache
from pathlib import Path
import shutil
import urllib.request
import zipfile

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score


# Hugging Face dataset download URL
DATASET_URL = (
    "https://huggingface.co/datasets/Eku003/fraudguard_data/"
    "resolve/main/creditcardfraud.zip"
)

# Local dataset path
LOCAL_DATASET_PATH = Path("data/raw/creditcard.csv")

# Cloud cache location
CACHE_DIR = Path.home() / ".cache" / "fraudguard"
CACHED_ZIP_PATH = CACHE_DIR / "creditcardfraud.zip"
CACHED_CSV_PATH = CACHE_DIR / "creditcard.csv"


def get_dataset_path():
    """
    Find the dataset locally or download and extract it from Hugging Face.
    """

    # 1. Use the existing local CSV if available
    if LOCAL_DATASET_PATH.exists():
        return LOCAL_DATASET_PATH

    # 2. Use an already extracted cloud copy
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if CACHED_CSV_PATH.exists():
        return CACHED_CSV_PATH

    # 3. Download the ZIP from Hugging Face
    try:
        request = urllib.request.Request(
            DATASET_URL,
            headers={"User-Agent": "FraudGuard/1.0"}
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            with open(CACHED_ZIP_PATH, "wb") as output_file:
                shutil.copyfileobj(response, output_file)

        # 4. Extract only the required CSV
        with zipfile.ZipFile(CACHED_ZIP_PATH, "r") as archive:
            csv_files = [
                name for name in archive.namelist()
                if Path(name).name == "creditcard.csv"
            ]

            if not csv_files:
                raise FileNotFoundError(
                    "creditcard.csv was not found inside the downloaded ZIP."
                )

            with archive.open(csv_files[0]) as source:
                with open(CACHED_CSV_PATH, "wb") as destination:
                    shutil.copyfileobj(source, destination)

        return CACHED_CSV_PATH

    except Exception as exc:
        raise RuntimeError(
            f"Could not download or extract the FraudGuard dataset: {exc}"
        ) from exc


@st.cache_data
def load_dataset(path=None):
    """Load the reference dataset once per Streamlit cache."""

    dataset_path = Path(path) if path else get_dataset_path()

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    return pd.read_csv(dataset_path)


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
