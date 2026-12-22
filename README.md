# FraudGuard 🛡️
### Explainable Credit Card Fraud Detection System

FraudGuard is an end-to-end machine learning application designed to identify potentially fraudulent credit card transactions. It combines machine learning, model explainability, a FastAPI prediction backend, and an interactive Streamlit dashboard.

The project focuses not only on detecting fraud, but also on understanding model decisions and balancing missed fraud cases against false alarms.

---

## 🚀 Key Features

- **Multiple ML Models:** Logistic Regression, Random Forest, and XGBoost.
- **Cost-Based Model Selection:** Decision thresholds optimized using validation data and an assumed business-cost ratio.
- **Individual Predictions:** Analyze transactions and obtain fraud probabilities and risk categories.
- **Batch Predictions:** Upload CSV files for multiple transaction predictions.
- **SHAP Explainability:** Understand which features influence individual transaction predictions, including transactions selected from batch results.
- **Model Evaluation:** Confusion matrices, precision, recall, F1-score, Average Precision, and PR-AUC.
- **Threshold Analysis:** Explore how different decision thresholds affect fraud detection and false alarms.
- **Business Cost Analysis:** Compare the costs associated with false negatives and false positives.
- **Prediction History:** Track predictions during the current application session.
- **Downloadable Reports:** Export prediction results.
- **Fraud Alerts:** Highlight high-risk transactions.
- **REST API:** Serve predictions through FastAPI.
- **Interactive Dashboard:** Streamlit interface with dark/light themes.

---

## 🧠 Machine Learning Approach

### Dataset

The project uses the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

| Property | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Input features | 30 |
| Target variable | `Class` |

The dataset is highly imbalanced, so accuracy alone is not sufficient to evaluate model performance.

### Data Splitting

To preserve the chronological order of transactions, the dataset is divided into:

| Partition | Percentage |
|---|---:|
| Training | 64% |
| Validation | 16% |
| Testing | 20% |

The same chronological split is used for all three models.

### Models Implemented

1. Logistic Regression
2. Random Forest
3. XGBoost

Class imbalance is addressed using class weights for Logistic Regression and Random Forest, and `scale_pos_weight` for XGBoost.

### Threshold Optimization

Instead of relying on the default probability threshold of 0.5, each model's threshold is selected using the validation dataset.

The assumed business cost is:

- False Negative (missed fraud): 50 units
- False Positive (false alert): 1 unit

The objective is to minimize:

`Business Cost = (50 × False Negatives) + (1 × False Positives)`

The test dataset is kept separate for final evaluation.

---

## 📊 Model Performance

The following results were obtained on the held-out test dataset using thresholds selected on validation data.

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Threshold | 0.84 | 0.05 | 0.11 |
| Precision | 0.2230 | 0.5175 | 0.5421 |
| Recall | **0.8533** | 0.7867 | 0.7733 |
| F1-score | 0.3536 | 0.6243 | **0.6374** |
| Average Precision | 0.7377 | **0.8073** | 0.7852 |
| PR-AUC | 0.7308 | **0.8109** | 0.7850 |
| False Positives | 223 | 55 | **49** |
| False Negatives | **11** | 16 | 17 |
| Test Business Cost | **773** | 855 | 899 |

### Model Selection

Logistic Regression is selected as the current cost-optimized model under the assumed 50:1 false-negative-to-false-positive cost ratio.

However:

- Random Forest achieves the highest Average Precision and PR-AUC.
- XGBoost achieves the highest precision and F1-score.
- Logistic Regression achieves the highest recall and lowest test business cost.

This demonstrates that the best model depends on the business objective and the relative cost of different prediction errors.

### Model Comparison Visualizations

**Precision-Recall Curve Comparison**

![Precision Recall Comparison](model_pr_comparison.png)

**Confusion Matrix Comparison**

![Confusion Matrix Comparison](confusion_matrix_comparison.png)

---

## 🔍 Explainable AI — SHAP

FraudGuard integrates SHAP (SHapley Additive exPlanations) to make individual predictions more interpretable.

The explainability module uses SHAP's `LinearExplainer` with the saved Logistic Regression pipeline.

It provides:

- Feature contributions influencing fraud predictions.
- Features pushing the prediction towards or away from fraud.
- SHAP waterfall visualizations.
- Explanations for individual transactions.
- On-demand explanations for selected transactions from uploaded CSV batches.

SHAP values are expressed in model-output (log-odds) units. They describe model contributions, not causal relationships.

---

## 🖥️ Application Architecture

FraudGuard uses a separate frontend and backend architecture.

```text
                  User
                   |
                   v
          Streamlit Dashboard
                   |
                   v
              FastAPI
                   |
                   v
          Saved ML Model
                   |
                   v
       Fraud Probability & Result
                   |
                   v
          Dashboard Display
```

### Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Model Persistence | Joblib |
| Environment Management | uv |

---

## ⚙️ Installation and Local Setup

### Prerequisites

- Python 3.12 or later
- uv package manager
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Eku003/FraudGuard.git
cd FraudGuard
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Download the dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Create the required directory:

```bash
mkdir -p data/raw
```

Place the extracted `creditcard.csv` file inside:

```text
data/raw/creditcard.csv
```

The dataset is not included in this repository.

### 4. Generate the trained model

The trained model artifact is excluded from GitHub.

After downloading the dataset, run:

```bash
uv run python save_model.py
```

This trains the Logistic Regression pipeline on the chronological training partition and generates:

```text
fraud_model.joblib
```

The saved bundle contains the trained model, decision threshold, and ordered feature names.

### 5. Start the FastAPI backend

Open the first terminal:

```bash
uv run uvicorn app:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the Streamlit dashboard

Open a second terminal:

```bash
uv run streamlit run streamlit_app.py
```

Open the local URL displayed in your terminal, usually:

http://localhost:8501

---

## 🔌 API Usage

FraudGuard exposes a REST API through FastAPI.

### Prediction Endpoint

`POST /predict`

The request must contain all 30 numerical input features:

- `Time`
- `V1` through `V28`
- `Amount`

Example request structure:

```json
{
  "data": {
    "Time": 0.0,
    "V1": -1.35,
    "V2": -0.07
  }
}
```

The example above is abbreviated. A real request must include all 30 features.

Example response:

```json
{
  "fraud_probability": 0.033,
  "threshold": 0.84,
  "prediction": "LEGITIMATE"
}
```

The API validates missing features, unexpected features, and numerical input types.

Interactive documentation is available at:

http://127.0.0.1:8000/docs

---

## 📁 Project Structure

```text
FraudGuard/
│
├── app.py
├── streamlit_app.py
├── dashboard_metrics.py
├── explainability.py
│
├── explore.py
├── prepare_data.py
├── train.py
├── compare_models.py
├── save_model.py
├── test_model.py
├── plot_confusion_matrices.py
│
├── model_comparison.csv
├── model_pr_comparison.png
├── confusion_matrix_comparison.png
├── precision_recall_curve.png
│
├── pyproject.toml
├── uv.lock
├── README.md
├── README_SETUP.md
└── .gitignore
```

The dataset directory and generated model artifact are created locally and are not tracked in this repository.

---

## 🧪 Testing

The application was functionally tested for:

- Individual transaction predictions.
- Individual SHAP explanations.
- Labelled CSV batch predictions and evaluation metrics.
- Unlabelled CSV batch predictions.
- Selected-transaction batch explainability.
- Missing and unexpected CSV columns.
- Invalid target labels.
- Prediction history and report downloads.
- Fraud alerts.
- Decision threshold and business-cost analysis.
- FastAPI connectivity and API documentation.
- Dashboard navigation and dark/light themes.

---

## 🔮 Future Improvements

- Cloud deployment of the frontend and backend.
- Docker-based containerization.
- Automated model retraining.
- Model drift monitoring.
- Improved probability calibration.
- Additional explainability and evaluation methods.
- Production-grade authentication and API security.

---

## ⚠️ Disclaimer

FraudGuard is an educational machine learning project. The business-cost assumptions are illustrative and do not represent actual banking costs.

Model predictions are probabilistic and should not be used as the sole basis for real financial decisions.

---

## 👨‍💻 Author

**Eku003**

GitHub: https://github.com/Eku003

If you find this project useful, consider giving the repository a ⭐.


## Application Screenshots

### Overview Dashboard
![FraudGuard Dashboard](screenshots/dashboard.png)

### Individual Transaction Prediction
![Individual Prediction](screenshots/individual_prediction.png)

### SHAP Explainability
![SHAP Explanation](screenshots/shap_explanation.png)

### Batch Prediction
![Batch Predictions](screenshots/batch_predictions.png)

### Batch Evaluation
![Batch Evaluation](screenshots/batch_evaluation.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)

### Threshold and Business Cost Analysis
![Threshold Analysis](screenshots/threshold_analysis.png)
