import joblib
import pandas as pd
from pathlib import Path


MODEL_PATH = Path(
    "artifacts/model_trainer/model.pkl"
)

TEST_DATA_PATH = Path(
    "artifacts/data_transformation/test_unscaled.csv"
)

PREPROCESSOR_PATH = Path(
    "artifacts/data_transformation/preprocessor_unscaled.pkl"
)


# LOAD MODEL

model = joblib.load(MODEL_PATH)

print("\n" + "=" * 60)
print("MODEL INFORMATION")
print("=" * 60)

print("Model type:", type(model).__name__)

print("Number of trees:", len(model.estimators_))

print("Number of input features:", model.n_features_in_)

print("Model classes:", model.classes_)

print("\nModel feature names:")

model_features = getattr(model, "feature_names_in_", None)

if model_features is not None:

    print(model_features.tolist())

else:

    print("Feature names are not available.")


# INSPECT TEST DATA

print("\n" + "=" * 60)
print("TEST DATA INFORMATION")
print("=" * 60)

test_data = pd.read_csv(
    TEST_DATA_PATH,
    nrows=5
)

print("Number of columns:", len(test_data.columns))

print("\nTest data columns:")

print(test_data.columns.tolist())


# INSPECT PREPROCESSOR

print("\n" + "=" * 60)
print("PREPROCESSOR INFORMATION")
print("=" * 60)

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Preprocessor type:", type(preprocessor).__name__)

print("\nPreprocessor input features:")

input_features = getattr(
    preprocessor,
    "feature_names_in_",
    None
)

if input_features is not None:

    print(input_features.tolist())

else:

    print("Input feature names are not available.")


print("\nPreprocessor output features:")

try:

    output_features = preprocessor.get_feature_names_out()

    print(output_features.tolist())

except (AttributeError, ValueError) as e:

    print("Unable to retrieve output features:", e)