import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ARTIFACT PATHS

ORIGINAL_MODEL_PATH = Path(
    "artifacts/model_trainer/model.pkl"
)

COMPRESSED_MODEL_PATH = Path(
    "artifacts/model_trainer/model_compressed.pkl"
)

TEST_DATA_PATH = Path(
    "artifacts/data_transformation/test_unscaled.csv"
)

PREPROCESSOR_PATH = Path(
    "artifacts/data_transformation/preprocessor_unscaled.pkl"
)

TARGET_COLUMN = "is_canceled"


# LOAD MODELS

print("Loading original model...")

original_model = joblib.load(ORIGINAL_MODEL_PATH)

print("Loading compressed model...")

compressed_model = joblib.load(COMPRESSED_MODEL_PATH)

print("Both models loaded successfully.")


# LOAD PREPROCESSOR

preprocessor = joblib.load(PREPROCESSOR_PATH)


# VERIFY MODEL PROPERTIES

print("\n" + "=" * 60)
print("MODEL PROPERTY VERIFICATION")
print("=" * 60)

checks = {
    "Model type": (
        type(original_model) == type(compressed_model)
    ),

    "Hyperparameters": (
        original_model.get_params()
        == compressed_model.get_params()
    ),

    "Number of trees": (
        len(original_model.estimators_)
        == len(compressed_model.estimators_)
    ),

    "Number of features": (
        original_model.n_features_in_
        == compressed_model.n_features_in_
    ),

    "Model classes": np.array_equal(
        original_model.classes_,
        compressed_model.classes_
    ),

    "Feature names and ordering": np.array_equal(
        original_model.feature_names_in_,
        compressed_model.feature_names_in_
    ),

    "Preprocessor feature alignment": np.array_equal(
        preprocessor.get_feature_names_out(),
        original_model.feature_names_in_
    ),

    "Feature importance": np.allclose(
        original_model.feature_importances_,
        compressed_model.feature_importances_,
        rtol=0,
        atol=1e-12
    )
}

for name, result in checks.items():

    print(f"{name:35}: {'PASS' if result else 'FAIL'}")

if not all(checks.values()):

    raise RuntimeError(
        "Model property verification failed."
    )


# PREDICT TEST DATA IN BATCHES

print("\nRunning predictions on test dataset...")

actual_labels = []

original_predictions = []
compressed_predictions = []

original_probabilities = []
compressed_probabilities = []


for batch_number, batch in enumerate(
    pd.read_csv(TEST_DATA_PATH, chunksize=1000),
    start=1
):

    X_test = batch.drop(columns=[TARGET_COLUMN])

    y_test = batch[TARGET_COLUMN]

    if not np.array_equal(
        X_test.columns,
        original_model.feature_names_in_
    ):

        raise ValueError(
            "Test dataset feature ordering mismatch."
        )

    actual_labels.extend(y_test.to_numpy())

    original_predictions.extend(
        original_model.predict(X_test)
    )

    compressed_predictions.extend(
        compressed_model.predict(X_test)
    )

    original_probabilities.extend(
        original_model.predict_proba(X_test)
    )

    compressed_probabilities.extend(
        compressed_model.predict_proba(X_test)
    )

    print(f"Batch {batch_number} completed.")


# CONVERT RESULTS INTO ARRAYS

y_test = np.asarray(actual_labels)

original_predictions = np.asarray(
    original_predictions
)

compressed_predictions = np.asarray(
    compressed_predictions
)

original_probabilities = np.asarray(
    original_probabilities
)

compressed_probabilities = np.asarray(
    compressed_probabilities
)


# COMPARE PREDICTIONS

predictions_match = np.array_equal(
    original_predictions,
    compressed_predictions
)

probabilities_match = np.allclose(
    original_probabilities,
    compressed_probabilities,
    rtol=0,
    atol=1e-12
)

different_predictions = np.sum(
    original_predictions != compressed_predictions
)

maximum_probability_difference = np.max(
    np.abs(
        original_probabilities
        - compressed_probabilities
    )
)


# DISPLAY PREDICTION COMPARISON

print("\n" + "=" * 60)
print("PREDICTION VERIFICATION")
print("=" * 60)

print("Total test records:", len(y_test))

print("Predictions identical:", predictions_match)

print("Probabilities equivalent:", probabilities_match)

print("Different predictions:", different_predictions)

print(
    "Maximum probability difference:",
    maximum_probability_difference
)


# MODEL EVALUATION

def evaluate_model(y_true, predictions, probabilities):

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true, predictions
        ),

        "Recall": recall_score(
            y_true, predictions
        ),

        "F1 Score": f1_score(
            y_true, predictions
        ),

        "ROC AUC": roc_auc_score(
            y_true, probabilities[:, 1]
        )
    }


original_metrics = evaluate_model(
    y_test,
    original_predictions,
    original_probabilities
)

compressed_metrics = evaluate_model(
    y_test,
    compressed_predictions,
    compressed_probabilities
)


# CREATE COMPARISON REPORT

comparison_report = pd.DataFrame({
    "Original Model": original_metrics,
    "Compressed Model": compressed_metrics
})

comparison_report["Difference"] = (
    comparison_report["Original Model"]
    - comparison_report["Compressed Model"]
).abs()


print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(comparison_report.to_string())


# FINAL VERIFICATION

metrics_match = np.allclose(
    list(original_metrics.values()),
    list(compressed_metrics.values()),
    rtol=0,
    atol=1e-12
)

print("\n" + "=" * 60)

if (
    all(checks.values())
    and predictions_match
    and probabilities_match
    and metrics_match
):

    print("FINAL STATUS: VERIFICATION PASSED")

    print(
        "Compressed model is equivalent "
        "on the evaluated test dataset."
    )

else:

    print("FINAL STATUS: VERIFICATION FAILED")

    raise RuntimeError(
        "Do not replace the original model."
    )

print("=" * 60)