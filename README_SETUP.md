# FraudGuard – Streamlit website files

These files are designed to work with the existing project structure and files:

- `app.py` – existing FastAPI backend
- `fraud_model.joblib` – saved model bundle
- `data/raw/creditcard.csv` – original dataset
- `model_comparison.csv` – existing model comparison output (not required by this website version)

## Files to copy

Copy these two files into the root of your existing `fraud-detection` project:

- `streamlit_app.py`
- `dashboard_metrics.py`
- `explainability.py` – SHAP explanation logic

Do not replace `app.py`, `fraud_model.joblib`, or your training scripts.

## Dependencies

From the project root, run:

```bash
uv add streamlit requests pandas matplotlib seaborn scikit-learn joblib shap
```

## Run

Terminal 1 – start FastAPI:

```bash
uv run uvicorn app:app --reload
```

Terminal 2 – start Streamlit:

```bash
uv run streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Expected project structure

```text
fraud-detection/
├── app.py
├── streamlit_app.py
├── dashboard_metrics.py
├── explainability.py
├── fraud_model.joblib
├── data/
│   └── raw/
│       └── creditcard.csv
└── ...
```

## CSV batch input

A CSV must contain exactly the model input columns from the saved model bundle:
`Time`, `V1` through `V28`, and `Amount` (30 columns total).

An optional `Class` column is ignored. Other extra columns are rejected.
The current demo limits batch uploads to 1,000 rows.

## Important notes

- The app expects the FastAPI endpoint at `http://127.0.0.1:8000`.
- Prediction history is session-only and clears when the Streamlit session is reset.
- The risk category labels are display bands based on the model's decision threshold.
- Feature explanations show Logistic Regression coefficient contributions where available; they are not causal explanations.
- Threshold exploration uses the validation partition. The confusion matrix uses the held-out test partition.
- Only load `fraud_model.joblib` if it was created by you or another trusted source. Joblib/pickle files can execute code when loaded.

## New explanation and labelled-batch behaviour

- Individual transaction explanations use SHAP's LinearExplainer with a sample from the training partition as background. SHAP values are shown in model-output (log-odds) units.
- A CSV may optionally contain `Class` values 0 or 1. If present, FraudGuard calculates the uploaded-batch confusion matrix, accuracy, precision, recall and F1-score.
- If `Class` is absent, FraudGuard displays predictions and risk analytics only; it does not invent evaluation metrics.
