import joblib
from pathlib import Path


# MODEL PATHS

original_model_path = Path(
    "artifacts/model_trainer/model.pkl"
)

compressed_model_path = Path(
    "artifacts/model_trainer/model_compressed.pkl"
)


# CHECK ORIGINAL MODEL

if not original_model_path.exists():

    raise FileNotFoundError(
        f"Model not found: {original_model_path}"
    )


# LOAD TRAINED MODEL

print("Loading original model...")

model = joblib.load(original_model_path)

print("Model loaded successfully.")


# COMPRESS MODEL

print("Compressing model...")

joblib.dump(
    model,
    compressed_model_path,
    compress=3
)

print("Model compressed successfully.")


# CALCULATE FILE SIZES

original_size = (
    original_model_path.stat().st_size / (1024 ** 2)
)

compressed_size = (
    compressed_model_path.stat().st_size / (1024 ** 2)
)


# CALCULATE SIZE REDUCTION

size_reduction = (
    (original_size - compressed_size)
    / original_size
) * 100


# DISPLAY RESULTS

print("\n" + "=" * 50)

print("MODEL COMPRESSION REPORT")

print("=" * 50)

print(f"Original Model Size   : {original_size:.2f} MiB")

print(f"Compressed Model Size : {compressed_size:.2f} MiB")

print(f"Storage Saved         : {original_size - compressed_size:.2f} MiB")

print(f"Size Reduction        : {size_reduction:.2f}%")

print("=" * 50)


# CHECK GITHUB FILE SIZE LIMIT

if compressed_size < 100:

    print("Compressed model is below GitHub's 100 MiB limit.")

else:

    print("Further compression or Git LFS may be required.")