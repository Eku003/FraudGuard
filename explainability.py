import numpy as np
import pandas as pd
import shap


def _transform_for_estimator(model, frame):
    """Apply all fitted pipeline steps except the final classifier."""
    if hasattr(model, "steps"):
        transformer = model[:-1]
        estimator = model.steps[-1][1]
        transformed = transformer.transform(frame) if len(model.steps) > 1 else frame.to_numpy()
    else:
        estimator = model
        transformed = frame.to_numpy()
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return estimator, np.asarray(transformed)


def create_shap_explanation(bundle, transaction_data, dataset, background_size=100):
    """Create a SHAP LinearExplainer waterfall plot for a fitted linear classifier."""
    model = bundle["model"]
    feature_names = list(bundle["features"])
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model

    if not hasattr(estimator, "coef_"):
        raise TypeError(
            "The saved estimator is not a fitted linear model with coefficients. "
            "This SHAP implementation currently expects the Logistic Regression pipeline."
        )

    # Use training-period rows as the background distribution, not validation/test rows.
    train_end = int(len(dataset) * 0.64)
    background_frame = dataset.iloc[:train_end][feature_names].sample(
        n=min(background_size, train_end), random_state=42
    )
    instance_frame = pd.DataFrame([transaction_data], columns=feature_names)

    _, background_transformed = _transform_for_estimator(model, background_frame)
    _, instance_transformed = _transform_for_estimator(model, instance_frame)

    explainer = shap.LinearExplainer(estimator, background_transformed)
    shap_values = explainer(instance_transformed)
    values = np.asarray(shap_values.values)
    if values.ndim == 3:
        # For binary classifiers, select the positive/fraud class.
        values = values[:, :, 1]
    values = values.reshape(-1)

    base_values = np.asarray(shap_values.base_values)
    if base_values.ndim > 1:
        base_value = float(base_values.reshape(-1)[-1])
    else:
        base_value = float(base_values.reshape(-1)[0])

    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=instance_transformed.reshape(-1),
        feature_names=feature_names,
    )

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, max_display=10, show=False)
    figure = plt.gcf()
    figure.tight_layout()
    return explanation, figure
