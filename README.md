# Credit Card Fraud Detection

A machine learning project that detects potentially fraudulent credit card transactions using classification models. It compares Logistic Regression, Random Forest, and XGBoost, and exposes the selected model through a FastAPI application.

## Project Overview

Credit card fraud detection is an imbalanced classification problem. Fraudulent transactions represent a very small proportion of the dataset, making accuracy alone an unreliable evaluation metric.

This project focuses on identifying fraudulent transactions while balancing missed fraud cases against false alarms.

## Dataset

- **Source:** Kaggle – Credit Card Fraud Detection
- **Total transactions:** 284,807
- **Features:** 30 numerical features
- **Target:** `Class` (0 = Legitimate, 1 = Fraud)
- **Fraud cases:** 492

The dataset is chronologically divided into:
- Training: 64%
- Validation: 16%
- Testing: 20%

The same split is used for all three models.

## Models Implemented

1. Logistic Regression
2. Random Forest
3. XGBoost

A StandardScaler is used within the Logistic Regression pipeline. Class imbalance is addressed using class weights for Logistic Regression and Random Forest, and `scale_pos_weight` for XGBoost.

## Model Comparison

Each model's decision threshold is selected using validation data, based on an assumed business cost:

- False Negative (missed fraud): 50 units
- False Positive (false alarm): 1 unit

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Threshold | 0.84 | 0.05 | 0.11 |
| Precision | 0.2230 | 0.5175 | 0.5421 |
| Recall | 0.8533 | 0.7867 | 0.7733 |
| F1-score | 0.3536 | 0.6243 | 0.6374 |
| Average Precision | 0.7377 | 0.8073 | 0.7852 |
| PR-AUC | 0.7308 | 0.8109 | 0.7850 |
| False Positives | 223 | 55 | 49 |
| False Negatives | 11 | 16 | 17 |
| Test Business Cost | **773** | 855 | 899 |

### Model Selection

Logistic Regression is selected as the current cost-optimized model because it achieves the lowest test business cost under the assumed 50:1 false-negative-to-false-positive cost ratio.

Random Forest achieves the highest Average Precision and PR-AUC, while XGBoost achieves the highest F1-score.

The model selection is therefore dependent on the chosen business objective.

## Visualizations

### Precision-Recall Curve Comparison

![Precision Recall Comparison](model_pr_comparison.png)

### Confusion Matrix Comparison

![Confusion Matrix Comparison](confusion_matrix_comparison.png)

## API Development

The selected Logistic Regression pipeline is saved using Joblib and served through FastAPI.

### API Features

- Fraud probability prediction
- Threshold-based classification
- Missing feature validation
- Unexpected feature validation
- Numerical input validation

### Run Locally

Install dependencies:

```bash
uv sync
```

Start the API:

```bash
uv run uvicorn app:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Prediction Endpoint

**POST** `/predict`

Expected request structure:

```json
{
  "data": {
    "Time": 0.0,
    "V1": -1.35,
    "V2": -0.07
  }
}
```

The actual request must include all 30 features: `Time`, `V1`–`V28`, and `Amount`.

Example response:

```json
{
  "fraud_probability": 0.033,
  "threshold": 0.84,
  "prediction": "LEGITIMATE"
}
```

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- FastAPI
- Uvicorn
- uv

## Project Structure

```text
fraud-detection/
├── data/
│   └── raw/
├── app.py
├── compare_models.py
├── explore.py
├── prepare_data.py
├── train.py
├── save_model.py
├── test_model.py
├── plot_confusion_matrices.py
├── model_comparison.csv
├── model_pr_comparison.png
├── confusion_matrix_comparison.png
├── fraud_model.joblib
├── pyproject.toml
├── uv.lock
└── README.md
```

## Future Improvements

- Docker containerization
- Improved model calibration and threshold optimization
- Additional model evaluation and testing
- Cloud deployment
- Monitoring for changing fraud patterns

## Disclaimer

This is an educational machine learning project. The business cost assumptions are illustrative and do not represent actual banking costs. Model predictions should not be used as the sole basis for real financial decisions.