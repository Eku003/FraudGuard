import io
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

from explainability import create_shap_explanation

from dashboard_metrics import (
    load_dataset,
    load_model_bundle,
    get_test_metrics,
    get_validation_predictions,
    create_confusion_matrix,
)

# ---------------------------------------------------------
# Page setup and configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="FraudGuard | Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = "https://fraudguard-api-4cvx.onrender.com"

API_PREDICT_URL = f"{API_BASE_URL}/predict"

API_HEALTH_URL = f"{API_BASE_URL}/"

# ---------------------------------------------------------
# Theme
# ---------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

with st.sidebar:
    st.markdown("# 🛡️ FraudGuard")
    st.caption("Credit Card Fraud Detection")
    st.session_state.theme = st.selectbox(
        "Appearance",
        ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
    )

if st.session_state.theme == "Dark":
    bg = "#0e1525"
    panel = "#172338"
    text = "#edf2f7"
    muted = "#a7b4c8"
    accent = "#60a5fa"
    border = "#293b55"
else:
    bg = "#f5f7fb"
    panel = "#ffffff"
    text = "#172033"
    muted = "#64748b"
    accent = "#2563eb"
    border = "#dbe3ef"

st.markdown(
    f"""
    <style>
    .stApp {{ background: {bg}; color: {text}; }}
    [data-testid="stSidebar"] {{ background: {panel}; }}
    [data-testid="stMetric"] {{
        background: {panel};
        border: 1px solid {border};
        padding: 16px 18px;
        border-radius: 13px;
    }}
    .fg-title {{ color: {text}; font-size: 2.25rem; font-weight: 800; }}
    .fg-subtitle {{ color: {muted}; font-size: 1rem; margin-bottom: 1.2rem; }}
    .fg-card {{
        background: {panel}; border: 1px solid {border};
        padding: 16px; border-radius: 13px; margin-bottom: 10px;
    }}
    div[data-testid="stAlert"] {{ border-radius: 10px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="fg-title">🛡️ FraudGuard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="fg-subtitle">Intelligent credit card transaction monitoring and fraud risk analysis</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Cached resources and helper functions
# ---------------------------------------------------------
@st.cache_data
def get_data():
    return load_dataset()

@st.cache_resource
def get_bundle():
    return load_model_bundle()

def get_features():
    return get_bundle()["features"]

def api_status():
    try:
        response = requests.get(API_HEALTH_URL, timeout=3)
        return response.ok, response.json() if response.ok else response.text
    except requests.RequestException as exc:
        return False, str(exc)

def call_prediction(transaction_data):
    try:
        response = requests.post(
            API_PREDICT_URL,
            json={"data": transaction_data},
            timeout=20,
        )
        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ValueError(f"API returned HTTP {response.status_code}: {detail}")
        return response.json()
    except requests.RequestException as exc:
        raise ConnectionError(
            "Could not connect to the FastAPI backend. Start it in a separate terminal."
        ) from exc

def risk_category(probability, threshold):
    # Display-only bands derived from the deployed decision threshold.
    if probability >= threshold:
        return "High"
    if probability >= threshold * 0.5:
        return "Medium"
    return "Low"

def add_history(record):
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    st.session_state.prediction_history.insert(0, record)
    st.session_state.prediction_history = st.session_state.prediction_history[:500]

def show_prediction_result(result, transaction_data, source_label):
    probability = float(result["fraud_probability"])
    threshold = float(result["threshold"])
    prediction = result["prediction"]
    category = risk_category(probability, threshold)

    st.markdown("### Fraud risk assessment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud probability", f"{probability:.2%}")
    c2.metric("Risk category", category)
    c3.metric("Model decision", prediction)

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(f"Deployed decision threshold: {threshold:.2%}")

    if prediction == "FRAUD":
        st.error("Potentially fraudulent transaction — review recommended.")
    else:
        st.success("Transaction is below the model's fraud decision threshold.")

    with st.expander("Why did the model make this prediction?", expanded=True):
        st.caption(
            "SHAP explains how each input feature moves this Logistic Regression "
            "model's output relative to its baseline. Positive SHAP values push "
            "towards the fraud class; negative values push away. These are model "
            "associations, not proof of causation."
        )
        try:
            shap_explanation, shap_figure = create_shap_explanation(
                get_bundle(), transaction_data, get_data()
            )
            st.pyplot(shap_figure, use_container_width=True)
            plt.close(shap_figure)
            contribution_df = pd.DataFrame({
                "Feature": shap_explanation.feature_names,
                "SHAP value (log-odds)": shap_explanation.values,
            })
            contribution_df["Absolute impact"] = contribution_df["SHAP value (log-odds)"].abs()
            contribution_df = contribution_df.sort_values("Absolute impact", ascending=False).head(10)
            st.markdown("**Most influential features for this transaction**")
            st.dataframe(
                contribution_df[["Feature", "SHAP value (log-odds)"]].style.format(
                    {"SHAP value (log-odds)": "{:+.4f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(f"SHAP explanation could not be generated: {exc}")
            st.caption(
                "The prediction itself is still valid. Check that SHAP is installed "
                "and that fraud_model.joblib contains the expected fitted pipeline."
            )

    add_history({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source_label,
        "Fraud Probability": probability,
        "Risk Category": category,
        "Prediction": prediction,
    })

# ---------------------------------------------------------
# Navigation
# ---------------------------------------------------------
pages = [
    "Overview",
    "Transaction Analysis",
    "Model Insights",
    "History & Alerts",
    "About",
]
page = st.sidebar.radio("Navigation", pages)
st.sidebar.divider()

api_ok, api_message = api_status()
if api_ok:
    st.sidebar.success("API connected")
else:
    st.sidebar.error("API disconnected")

# Load project resources
try:
    dataset = get_data()
    bundle = get_bundle()
    feature_names = bundle["features"]
    deployed_threshold = float(bundle["threshold"])
except Exception as exc:
    st.error(f"Could not load the project dataset or model: {exc}")
    st.stop()

# ---------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------
if page == "Overview":
    st.header("Overview Dashboard")
    st.write("A live summary of the reference dataset and the saved fraud detection model.")

    total = len(dataset)
    fraud_count = int((dataset["Class"] == 1).sum())
    legitimate_count = int((dataset["Class"] == 0).sum())
    fraud_rate = fraud_count / total if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transactions", f"{total:,}")
    c2.metric("Fraud transactions", f"{fraud_count:,}")
    c3.metric("Legitimate transactions", f"{legitimate_count:,}")
    c4.metric("Fraud share", f"{fraud_rate:.3%}")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Transaction class distribution")
        class_counts = dataset["Class"].value_counts().rename(
            index={0: "Legitimate", 1: "Fraud"}
        )
        st.bar_chart(class_counts)
    with right:
        st.subheader("Transaction amount distribution")
        amount_data = dataset[["Amount", "Class"]].copy()
        amount_data["Type"] = amount_data["Class"].map(
            {0: "Legitimate", 1: "Fraud"}
        )
        amount_summary = amount_data.groupby("Type")["Amount"].median()
        st.bar_chart(amount_summary)

    st.subheader("Transaction amount summary")
    a, b, c = st.columns(3)
    a.metric("Average amount", f"{dataset['Amount'].mean():,.2f}")
    b.metric("Median amount", f"{dataset['Amount'].median():,.2f}")
    c.metric("Maximum amount", f"{dataset['Amount'].max():,.2f}")

    st.info(
        "Dataset statistics describe the historical reference dataset. "
        "They are not counts of transactions submitted by website visitors."
    )

# ---------------------------------------------------------
# 2. Transaction Analysis
# ---------------------------------------------------------
elif page == "Transaction Analysis":
    st.header("Transaction Analysis")
    mode = st.radio(
        "Analysis mode",
        ["Individual transaction", "CSV batch prediction"],
        horizontal=True,
    )

    if mode == "Individual transaction":
        st.write(
            "For a convenient demonstration, choose a reference transaction "
            "from the dataset. You can inspect and edit its feature values."
        )
        class_choice = st.selectbox(
            "Reference sample type",
            ["Legitimate example", "Fraud example"],
        )
        label = 0 if class_choice == "Legitimate example" else 1
        samples = dataset[dataset["Class"] == label]
        sample_position = st.number_input(
            "Sample number",
            min_value=0,
            max_value=max(0, len(samples) - 1),
            value=0,
            step=1,
        )
        sample = samples.iloc[int(sample_position)]
        transaction = sample[feature_names].to_dict()

        st.caption(
            "The dataset's Class label is not sent to the model. "
            "It is only available for this reference-sample demonstration."
        )
        with st.expander("Inspect transaction features", expanded=False):
            st.dataframe(
                pd.DataFrame([transaction]),
                use_container_width=True,
                hide_index=True,
            )
            edit_values = st.checkbox("Allow editing numeric feature values")
            if edit_values:
                edited = {}
                cols = st.columns(3)
                for i, feature in enumerate(feature_names):
                    with cols[i % 3]:
                        edited[feature] = st.number_input(
                            feature,
                            value=float(transaction[feature]),
                            format="%.6f",
                            key=f"single_{feature}",
                        )
                transaction = edited

        if st.button("Analyze transaction", type="primary"):
            try:
                result = call_prediction(transaction)
                show_prediction_result(result, transaction, "Individual")
                st.caption(f"Reference dataset label: {'FRAUD' if label else 'LEGITIMATE'}")
            except Exception as exc:
                st.error(str(exc))

    else:
        st.write(
            "Upload a CSV with the 30 model features: Time, V1–V28 and Amount. "
            "If the CSV includes a Class column with true labels (0 = legitimate, "
        "1 = fraud), FraudGuard will also evaluate the batch with a confusion "
        "matrix and classification metrics. Without Class, it will show "
        "predictions and risk analytics only."
        )
        uploaded = st.file_uploader("Choose transaction CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                st.subheader("Uploaded data preview")
                st.dataframe(batch_df.head(10), use_container_width=True)

                if batch_df.empty:
                    st.warning("The CSV has column headers but no transaction rows.")
                else:
                    has_labels = "Class" in batch_df.columns
                    true_labels = None
                    if has_labels:
                        label_values = pd.to_numeric(batch_df["Class"], errors="coerce")
                        if label_values.isna().any() or not set(label_values.unique()).issubset({0, 1}):
                            st.error("Class must contain only numeric labels 0 (legitimate) or 1 (fraud), with no missing values.")
                            st.stop()
                        true_labels = label_values.astype(int).to_numpy()
                        st.success("Class column detected: batch evaluation will be available.")
                    else:
                        st.info("No Class column detected: predictions will be shown without evaluation metrics.")

                    feature_df = batch_df.drop(columns=["Class"]) if has_labels else batch_df.copy()
                    missing = sorted(set(feature_names) - set(feature_df.columns))
                    extra = sorted(set(feature_df.columns) - set(feature_names))
                    if missing:
                        st.error(f"Missing required columns: {missing}")
                    elif extra:
                        st.error(f"Unexpected columns: {extra}")
                    else:
                        numeric_df = feature_df[feature_names].apply(pd.to_numeric, errors="coerce")
                        invalid_count = int(numeric_df.isna().sum().sum())
                        if invalid_count:
                            st.error(
                                f"Found {invalid_count} missing or non-numeric feature values. "
                                "Correct the CSV and upload it again."
                            )
                        elif len(numeric_df) > 1000:
                            st.warning("For this demo, batch uploads are limited to 1,000 rows.")
                        elif st.button("Analyze all transactions", type="primary"):
                            rows = []
                            progress = st.progress(0)
                            status = st.empty()
                            try:
                                for i, (_, row) in enumerate(numeric_df.iterrows(), start=1):
                                    payload = {k: float(v) for k, v in row.to_dict().items()}
                                    prediction = call_prediction(payload)
                                    prob = float(prediction["fraud_probability"])
                                    threshold = float(prediction["threshold"])
                                    rows.append({
                                        "Transaction": i,
                                        "Fraud Probability": prob,
                                        "Risk Category": risk_category(prob, threshold),
                                        "Prediction": prediction["prediction"],
                                    })
                                    progress.progress(i / len(numeric_df))
                                    status.write(f"Analyzed {i} of {len(numeric_df)} transactions")

                                results_df = pd.DataFrame(rows)
                                if true_labels is not None:
                                    results_df["Actual Label"] = ["FRAUD" if y == 1 else "LEGITIMATE" for y in true_labels]
                                    y_pred = (results_df["Prediction"] == "FRAUD").astype(int).to_numpy()
                                    tn, fp, fn, tp = confusion_matrix(true_labels, y_pred, labels=[0, 1]).ravel()
                                    st.subheader("Batch evaluation — uploaded labelled data")
                                    m1, m2, m3, m4 = st.columns(4)
                                    m1.metric("Accuracy", f"{accuracy_score(true_labels, y_pred):.2%}")
                                    m2.metric("Precision", f"{precision_score(true_labels, y_pred, zero_division=0):.2%}")
                                    m3.metric("Recall", f"{recall_score(true_labels, y_pred, zero_division=0):.2%}")
                                    m4.metric("F1-score", f"{f1_score(true_labels, y_pred, zero_division=0):.2%}")

                                    cm_fig, cm_ax = plt.subplots(figsize=(6, 4))
                                    import seaborn as sns
                                    sns.heatmap(
                                        [[tn, fp], [fn, tp]], annot=True, fmt=",d", cmap="Blues", cbar=False,
                                        xticklabels=["Legitimate", "Fraud"],
                                        yticklabels=["Legitimate", "Fraud"], ax=cm_ax,
                                    )
                                    cm_ax.set_xlabel("Predicted label")
                                    cm_ax.set_ylabel("Actual label")
                                    cm_ax.set_title("Uploaded Batch Confusion Matrix")
                                    cm_fig.tight_layout()
                                    st.pyplot(cm_fig, use_container_width=False)
                                    plt.close(cm_fig)
                                    st.caption(f"TN: {tn:,} | FP: {fp:,} | FN: {fn:,} | TP: {tp:,}")
                                else:
                                    st.subheader("Batch prediction summary")
                                    st.info("No actual labels were supplied. A confusion matrix and classification metrics cannot be calculated for this upload.")

                                st.session_state.last_batch_results = results_df
                                # Keep the exact feature rows aligned with the predictions so
                                # a user can request an explanation for any batch transaction.
                                st.session_state.last_batch_features = numeric_df[feature_names].reset_index(drop=True).copy()
                                st.success("Batch analysis completed.")
                                st.dataframe(
                                    results_df.style.format({"Fraud Probability": "{:.2%}"}),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                                frauds = int((results_df["Prediction"] == "FRAUD").sum())
                                c1, c2, c3 = st.columns(3)
                                c1.metric("Analyzed", len(results_df))
                                c2.metric("Potential fraud", frauds)
                                c3.metric("Legitimate", len(results_df) - frauds)
                                st.subheader("Fraud probability distribution")
                                st.bar_chart(results_df["Fraud Probability"].value_counts(bins=10).sort_index())

                                for _, result_row in results_df.iterrows():
                                    add_history({
                                        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                        "Source": "CSV batch",
                                        "Fraud Probability": float(result_row["Fraud Probability"]),
                                        "Risk Category": result_row["Risk Category"],
                                        "Prediction": result_row["Prediction"],
                                    })
                                csv_bytes = results_df.to_csv(index=False).encode("utf-8")
                                st.download_button(
                                    "Download batch prediction and evaluation report",
                                    data=csv_bytes,
                                    file_name="fraudguard_batch_predictions.csv",
                                    mime="text/csv",
                                )
                            except Exception as exc:
                                st.error(f"Batch prediction stopped: {exc}")
                # Explain one selected row from the most recently analyzed batch.
                if (
                    "last_batch_results" in st.session_state
                    and "last_batch_features" in st.session_state
                ):
                    st.divider()
                    st.subheader("Explain a transaction from this batch")
                    saved_results = st.session_state.last_batch_results
                    saved_features = st.session_state.last_batch_features

                    if len(saved_results) == len(saved_features) and not saved_results.empty:
                        selected_transaction = st.selectbox(
                            "Select transaction to explain",
                            options=saved_results["Transaction"].tolist(),
                            format_func=lambda transaction_id: (
                                f"Transaction {transaction_id} — "
                                f"{saved_results.iloc[int(transaction_id) - 1]['Prediction']} "
                                f"({saved_results.iloc[int(transaction_id) - 1]['Fraud Probability']:.2%} fraud probability)"
                            ),
                            key="batch_explanation_selection",
                        )

                        if st.button("Explain selected transaction", type="primary"):
                            try:
                                selected_position = int(selected_transaction) - 1
                                selected_data = saved_features.iloc[selected_position].to_dict()
                                selected_result = saved_results.iloc[selected_position]

                                st.markdown(
                                    f"**Transaction {selected_transaction}** · "
                                    f"Prediction: **{selected_result['Prediction']}** · "
                                    f"Fraud probability: **{selected_result['Fraud Probability']:.2%}**"
                                )
                                st.caption(
                                    "Positive SHAP values push the model towards the fraud class; "
                                    "negative values push it away. These are model associations, "
                                    "not proof of causation."
                                )

                                shap_explanation, shap_figure = create_shap_explanation(
                                    get_bundle(), selected_data, get_data()
                                )
                                st.pyplot(shap_figure, use_container_width=True)
                                plt.close(shap_figure)

                                batch_contributions = pd.DataFrame({
                                    "Feature": shap_explanation.feature_names,
                                    "SHAP value (log-odds)": shap_explanation.values,
                                })
                                batch_contributions["Absolute impact"] = (
                                    batch_contributions["SHAP value (log-odds)"].abs()
                                )
                                batch_contributions = batch_contributions.sort_values(
                                    "Absolute impact", ascending=False
                                ).head(10)

                                st.markdown("**Most influential features for this transaction**")
                                st.dataframe(
                                    batch_contributions[["Feature", "SHAP value (log-odds)"]].style.format(
                                        {"SHAP value (log-odds)": "{:+.4f}"}
                                    ),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                            except Exception as exc:
                                st.error(f"Batch transaction explanation could not be generated: {exc}")
                    else:
                        st.warning("The saved batch results and input rows do not match. Please analyze the CSV again.")

            except pd.errors.EmptyDataError:
                st.error("The uploaded CSV is empty.")
            except pd.errors.ParserError:
                st.error("The file could not be parsed as a valid CSV.")
            except Exception as exc:
                st.error(f"Could not process the uploaded file: {exc}")

# ---------------------------------------------------------
# 3. Model Insights
# ---------------------------------------------------------
elif page == "Model Insights":
    st.header("Model Insights")
    st.write(
        "The confusion matrix below evaluates the deployed model on the held-out "
        "chronological test set. Threshold exploration uses validation data."
    )

    try:
        test_metrics = get_test_metrics()
        c1, c2, c3 = st.columns(3)
        c1.metric("Precision", f"{test_metrics['precision']:.2%}")
        c2.metric("Recall", f"{test_metrics['recall']:.2%}")
        c3.metric("Deployed threshold", f"{deployed_threshold:.2f}")

        st.subheader("Confusion matrix — held-out test set")
        fig = create_confusion_matrix(test_metrics)
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

        st.caption(
            f"TN: {test_metrics['tn']:,} | FP: {test_metrics['fp']:,} | "
            f"FN: {test_metrics['fn']:,} | TP: {test_metrics['tp']:,}"
        )
    except Exception as exc:
        st.error(f"Could not calculate test metrics: {exc}")

    st.divider()
    st.subheader("Decision threshold analysis")
    st.caption(
        "This interactive analysis uses the validation split only. "
        "It does not change the deployed model's saved threshold."
    )
    threshold_value = st.slider(
        "Explore decision threshold",
        min_value=0.01,
        max_value=0.99,
        value=float(deployed_threshold),
        step=0.01,
    )
    fn_cost = st.number_input(
        "Assumed cost of a missed fraud (false negative)",
        min_value=1,
        max_value=10000,
        value=50,
        step=1,
    )
    fp_cost = st.number_input(
        "Assumed cost of a false alert (false positive)",
        min_value=1,
        max_value=10000,
        value=1,
        step=1,
    )

    try:
        y_val, p_val = get_validation_predictions()
        pred_val = (p_val >= threshold_value).astype(int)
        tp = int(((y_val == 1) & (pred_val == 1)).sum())
        tn = int(((y_val == 0) & (pred_val == 0)).sum())
        fp = int(((y_val == 0) & (pred_val == 1)).sum())
        fn = int(((y_val == 1) & (pred_val == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total_cost = fn_cost * fn + fp_cost * fp

        a, b, c, d = st.columns(4)
        a.metric("Precision", f"{precision:.2%}")
        b.metric("Recall", f"{recall:.2%}")
        c.metric("False positives", f"{fp:,}")
        d.metric("False negatives", f"{fn:,}")
        st.metric("Estimated validation cost", f"{total_cost:,} cost units")
        st.caption(
            f"Cost formula: ({fn} missed fraud × {fn_cost}) + "
            f"({fp} false alerts × {fp_cost}) = {total_cost:,}"
        )

        st.subheader("Business cost comparison")
        cost_rows = []
        for candidate in [0.05, 0.10, 0.20, 0.40, 0.60, 0.84]:
            pred = (p_val >= candidate).astype(int)
            candidate_fp = int(((y_val == 0) & (pred == 1)).sum())
            candidate_fn = int(((y_val == 1) & (pred == 0)).sum())
            cost_rows.append({
                "Threshold": candidate,
                "False positives": candidate_fp,
                "False negatives": candidate_fn,
                "Estimated cost": fp_cost * candidate_fp + fn_cost * candidate_fn,
            })
        cost_df = pd.DataFrame(cost_rows)
        st.dataframe(
            cost_df.style.format({"Threshold": "{:.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(cost_df.set_index("Threshold")["Estimated cost"])
    except Exception as exc:
        st.error(f"Could not calculate validation threshold analysis: {exc}")

# ---------------------------------------------------------
# 4. History & Alerts
# ---------------------------------------------------------
elif page == "History & Alerts":
    st.header("Prediction History & Fraud Alerts")
    history = st.session_state.get("prediction_history", [])

    if not history:
        st.info(
            "No predictions have been made in this browser session yet. "
            "Run an individual or batch analysis to populate this page."
        )
    else:
        history_df = pd.DataFrame(history)
        fraud_df = history_df[history_df["Prediction"] == "FRAUD"].copy()

        c1, c2, c3 = st.columns(3)
        c1.metric("Session predictions", len(history_df))
        c2.metric("Potential fraud alerts", len(fraud_df))
        c3.metric(
            "Highest fraud probability",
            f"{history_df['Fraud Probability'].max():.2%}",
        )

        st.subheader("Fraud alerts")
        if fraud_df.empty:
            st.success("No transactions have been flagged as fraud in this session.")
        else:
            st.dataframe(
                fraud_df.style.format({"Fraud Probability": "{:.2%}"}),
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("All prediction history")
        st.dataframe(
            history_df.style.format({"Fraud Probability": "{:.2%}"}),
            use_container_width=True,
            hide_index=True,
        )
        report_csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download session prediction report",
            data=report_csv,
            file_name="fraudguard_prediction_history.csv",
            mime="text/csv",
        )

        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()

    if "last_batch_results" in st.session_state:
        st.divider()
        st.subheader("Most recent batch report")
        latest = st.session_state.last_batch_results
        st.download_button(
            "Download latest batch results",
            data=latest.to_csv(index=False).encode("utf-8"),
            file_name="fraudguard_latest_batch.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------
# 5. About
# ---------------------------------------------------------
elif page == "About":
    st.header("About FraudGuard")
    st.write(
        "FraudGuard is an educational machine-learning application that estimates "
        "whether a credit-card transaction resembles fraudulent activity."
    )

    st.subheader("Model information")
    st.markdown(
        f"""
        - **Selected model:** Logistic Regression
        - **Decision threshold:** `{deployed_threshold:.2f}`
        - **Input features:** `{len(feature_names)}`
        - **Dataset:** European credit-card transactions dataset
        - **Split strategy:** chronological train / validation / test split
        - **Compared algorithms:** Logistic Regression, Random Forest and XGBoost
        """
    )

    st.subheader("Technology stack")
    st.write(
        "Python · Pandas · NumPy · Scikit-learn · XGBoost · FastAPI · "
        "Streamlit · Matplotlib"
    )

    st.subheader("API connection")
    if api_ok:
        st.success("FastAPI backend is reachable.")
    else:
        st.error("FastAPI backend is not reachable.")
        st.caption(api_message)

    st.markdown(f"[Open interactive API documentation]({API_BASE_URL}/docs)")
    st.code(f"API endpoint: POST {API_PREDICT_URL}")

    st.warning(
        "Educational demonstration only. The dataset contains anonymized features, "
        "and model predictions should not be used as the sole basis for real financial "
        "decisions. A real payment system would require additional security, monitoring, "
        "privacy controls, and validation."
    )

st.sidebar.caption("FraudGuard · Educational ML project")
