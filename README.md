# Hotel Booking Cancellation Prediction

[![Hotel Booking CI](https://github.com/greeshavaishnavi09/Hotel_Booking_Cancellation_Prediction/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/greeshavaishnavi09/Hotel_Booking_Cancellation_Prediction/actions/workflows/ci.yaml)
[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://hotel-booking-cancellation-greesha.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end machine learning and MLOps portfolio project that estimates the likelihood of a hotel booking being cancelled. It combines a modular training pipeline, a Random Forest classifier, a reusable inference pipeline, an interactive Streamlit application, Docker containerization, automated CI tests, and free cloud hosting.

**[Try the live application](https://hotel-booking-cancellation-greesha.streamlit.app/)** · [View source code](https://github.com/greeshavaishnavi09/Hotel_Booking_Cancellation_Prediction) · [View CI workflow runs](https://github.com/greeshavaishnavi09/Hotel_Booking_Cancellation_Prediction/actions)

> The live demo is hosted on Streamlit Community Cloud. If the app has gone to sleep, follow the on-screen wake-up prompt and allow time for it to start. Use fictional booking details for the demonstration.

## Project highlights

| | Result |
| --- | ---: |
| Dataset | 119,390 hotel bookings |
| Classifiers compared | 6 |
| Selected model | Random Forest (200 trees) |
| Accuracy | 89.23% |
| F1 score | 85.16% |
| ROC-AUC | 0.9596 |
| Serialized model size | 38.74 MiB (81.41% reduction) |
| Deployment | Streamlit Community Cloud |
| Automation | GitHub Actions CI with pytest and Docker smoke tests |

The evaluation figures are from the project's existing test split, which was also used to choose the best model; they are not an independent post-selection estimate of generalization.

## 1. Business problem

Hotel cancellations can make demand forecasting, room allocation, staffing, and revenue planning more difficult. This project provides a decision-support prototype that predicts whether a booking is likely to be cancelled using booking attributes such as lead time, guest composition, market segment, deposit type, previous cancellations, and special requests.

- **Target:** `is_canceled` — 1 indicates a cancellation, 0 indicates a non-cancellation.
- **Task:** Binary classification.
- **Output:** Predicted class and the model's estimated probability of cancellation.
- **Intended use:** Educational demonstration of booking-risk assessment; not a production booking or pricing system.

## 2. Dataset and preprocessing

**Source:** [Hotel Booking Demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), containing city and resort hotel bookings.

The training workflow uses an 80/20 stratified split with random state 42 (95,512 training rows and 23,878 test rows). The two saved preprocessing pipelines are fitted only on the training partition.

| Step | Implementation |
| --- | --- |
| Data ingestion | Download the dataset with the Kaggle API and extract the archive |
| Data validation | Validate dataset columns against the configured schema |
| Exploratory data analysis | Explore distributions, missing values, relationships, and cancellation patterns in research notebooks |
| Leakage prevention | Remove `reservation_status` and `reservation_status_date`, which describe the reservation outcome |
| Feature engineering | `total_nights = stays_in_weekend_nights + stays_in_week_nights`; `total_guests = adults + children + babies` (missing children treated as zero for this derived feature) |
| Missing values | Median imputation for numerical features; most-frequent imputation for categorical features |
| Encoding | One-hot encode categorical features, including agent and company IDs; ignore unknown categories |
| Scaling | Standardize numerical features for the scaled-model experiments; retain unscaled numerical inputs for tree-based models |

The inference pipeline applies the saved **unscaled preprocessor** used by the deployed Random Forest and verifies transformed feature names and order against the trained model.

## 3. Architecture

```mermaid
flowchart TD
    A[Kaggle hotel booking dataset] --> B[Data ingestion and validation]
    B --> C[Feature engineering and preprocessing]
    E[EDA and model experiments] -. informs .-> C
    C --> D[Stratified train and test data]
    D --> F[Train and compare six classifiers]
    F --> G[Select by F1 score and evaluate]
    G --> H[Compressed Random Forest artifact]
    C --> I[Saved unscaled preprocessor]
    H --> J[GitHub repository]
    I --> J
    K[Source code and configuration] --> J
    J --> L[GitHub Actions CI]
    L --> M[pytest tests]
    M --> N[Docker build and smoke tests]
    J --> O[Streamlit Community Cloud]
    O --> P[Cached prediction pipeline]
    Q[User booking details] --> P
    P --> R[Cancellation class and probability]
```

The CI and cloud deployment paths are separate: GitHub Actions verifies the custom Docker image, while Streamlit Community Cloud builds its own managed environment directly from the repository.

## 4. Model experiments and results

Six algorithms were trained and compared using classification metrics.

| Model | Accuracy | Precision | Recall | Specificity | F1 score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8277 | 0.7416 | 0.8210 | 0.8316 | 0.7793 |
| Decision Tree | 0.8680 | 0.8162 | 0.8306 | 0.8899 | 0.8233 |
| **Random Forest** | **0.8923** | **0.8698** | **0.8341** | **0.9266** | **0.8516** |
| Linear SVM | 0.8268 | 0.7393 | 0.8225 | 0.8293 | 0.7787 |
| K-Nearest Neighbors | 0.8602 | 0.8213 | 0.7957 | 0.8982 | 0.8083 |
| Gaussian Naive Bayes | 0.6931 | 0.5574 | 0.8323 | 0.6112 | 0.6677 |

Random Forest achieved the highest F1 score in this comparison. F1 was used as the selection criterion to balance precision and recall.

**Final Random Forest evaluation**

| Metric | Score |
| --- | ---: |
| Accuracy | 0.8923 |
| Precision | 0.8698 |
| Recall (sensitivity) | 0.8341 |
| Specificity | 0.9266 |
| F1 | 0.8516 |
| ROC-AUC | 0.9596 |
| Average precision (reported as PR-AUC in the project) | 0.9409 |
| Log loss | 0.2798 |

The deployed classifier has 200 estimators, `max_depth=None`, `max_features=None`, and random state 42. Its training uses the unscaled numerical preprocessing path.

**Evaluation limitation:** The same test partition was used for model comparison and final reporting. A future iteration should use cross-validation or a dedicated validation split for selection, followed by a truly untouched and preferably out-of-time test set.

## 5. Interactive web application

The Streamlit interface accepts booking information and calculates the engineered guest and stay totals. It loads the saved preprocessing and prediction pipeline on first use, caching the resource across reruns to avoid repeatedly loading the model.

The app displays a predicted cancellation class and probability. Two successful cloud demonstration cases:

| Example | Cancellation probability | Prediction |
| --- | ---: | --- |
| Default booking form | 34.50% | Likely not cancelled |
| Modified booking details | 73.00% | Likely cancelled |

[Open the live prediction application](https://hotel-booking-cancellation-greesha.streamlit.app/)

## 6. Engineering and deployment

### Model optimization

The original Random Forest joblib file was approximately 208.41 MiB. Lossless joblib compression (`compress=3`) reduced the model file to 38.74 MiB, allowing the inference artifact to be included in GitHub without changing model parameters.

- Storage saved: 169.67 MiB (81.41%).
- Verification: identical predicted labels and probabilities across 23,878 test records under single-worker verification.
- Model and preprocessor are loaded once per cached inference resource, rather than for every prediction.
- Compression reduces disk and transfer size, not necessarily runtime RAM.

The compressed model was verified before replacing the original deployment artifact.

### Docker and memory profiling

The custom [dockerfile](dockerfile) packages Python, pinned inference dependencies, source code, and the required artifacts. [Docker ignore rules](.dockerignore) exclude unnecessary datasets, notebooks, logs, and local credentials from the image.

A 512 MiB memory-constrained test failed during model initialization with an out-of-memory termination. The application successfully returned predictions with a 1 GiB limit; one post-prediction snapshot reported 564.8 MiB usage. These are local observations, not a production capacity guarantee.

Given the free-tier memory constraint, the live app was deployed on Streamlit Community Cloud rather than deploying the custom container on Render.

### Continuous integration

[GitHub Actions workflow](.github/workflows/ci.yaml) runs on pushes and pull requests targeting `main`, and supports manual runs. The Ubuntu runner:

1. Checks out the repository and installs pinned dependencies and pytest.
2. Runs two automated tests: artifact availability and the prediction pipeline (valid class and finite probability in the range 0–1).
3. Builds the custom Docker image.
4. Starts a temporary container and checks the Streamlit health endpoint.
5. Executes an inference smoke test inside the container.
6. Collects logs and cleans up the container.

The CI pipeline validates the existing trained artifacts; it does not retrain the model or publish the image.

### Cloud hosting and updates

Streamlit Community Cloud pulls the source code and inference artifacts from GitHub, installs `requirements.txt`, and runs `app.py`. It has automatic GitHub-based application updates, independent of CI; deployment is **not yet gated on CI success**. The custom Docker image remains available for local execution and reproducible CI verification.

## 7. Repository structure

```text
Hotel_Booking_Cancellation_Prediction/
├── .github/workflows/
│   └── ci.yaml                  # Automated CI
├── artifacts/
│   ├── data_transformation/
│   │   └── preprocessor_unscaled.pkl
│   └── model_trainer/
│       └── model.pkl            # Compressed trained model
├── config/
│   └── config.yaml              # Artifact and pipeline paths
├── research/                   # EDA and model experiments
├── src/
│   └── Hotel_Booking_Cancellation_Prediction/
│       ├── components/         # Ingestion, validation, transformation, training,
│       │                       # evaluation and prediction logic
│       ├── config/             # Configuration manager
│       ├── constant/           # Shared paths and constants
│       ├── entity/             # Configuration dataclasses
│       ├── logging/            # Application logging
│       ├── pipeline/           # Stage orchestration
│       └── utils/              # Shared utilities
├── tests/
│   └── test_prediction.py
├── app.py                      # Streamlit entrypoint
├── main.py                     # Training pipeline entrypoint
├── params.yaml
├── schema.yaml
├── requirements.txt
├── dockerfile
├── .dockerignore
├── .gitignore
├── LICENSE
└── README.md
```

Raw and transformed datasets, temporary logs, and non-serving artifacts are generally excluded from version control. Only the two artifacts needed to serve the current model are included.

## 8. Run locally

The repository already includes the trained model and its preprocessor. **No Kaggle credentials or retraining are required for inference.**

### Option A — Python and Streamlit

Clone the repository and enter its root:

```bash
git clone https://github.com/greeshavaishnavi09/Hotel_Booking_Cancellation_Prediction.git
cd Hotel_Booking_Cancellation_Prediction
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. The `app.py` entrypoint adds the `src` directory to Python's import path.

The original training, Docker, and CI environment used Python 3.10. For fresh native installations, prefer a supported Python version such as 3.11, retain the pinned package versions, and verify predictions because persisted models can be sensitive to environment changes.

### Option B — Docker

With Docker running, execute from the repository root:

```bash
docker build -f dockerfile -t hotel-booking-cancellation:local .
docker run --rm -p 127.0.0.1:8501:8501 --name hotel-booking-local hotel-booking-cancellation:local
```

Open http://localhost:8501. Allow sufficient Docker memory; the application failed a 512 MiB cap in local tests and worked with 1 GiB for individual predictions. Stop the foreground container with Ctrl+C.

### Run automated tests

Install the inference dependencies as above, then install pytest:

```bash
python -m pip install "pytest>=8,<9"
```

Windows PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest tests/ -v
```

macOS/Linux:

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

The tests validate the bundled artifacts and a representative inference request.

### Optional — regenerate the training artifacts

Run the training workflow only when you intend to regenerate the artifacts. It requires the additional Kaggle client dependency and correctly configured Kaggle credentials for the dataset download. Never commit credentials to GitHub.

```powershell
python -m pip install kaggle
$env:PYTHONPATH = "$PWD\src"
python main.py
```

Run from the repository root in a separate development checkout if you want to preserve the bundled serving artifacts. The training pipeline can be computationally expensive and overwrites generated files; it is not part of the cloud startup or CI. The evaluation and inference configuration currently assumes the selected Random Forest and its unscaled preprocessor. If another model wins on retraining, review both configurations and revalidate feature alignment before deployment.

## 9. Tech stack

| Area | Tools |
| --- | --- |
| Data analysis | Python, pandas, NumPy, Matplotlib, Seaborn |
| Machine learning | scikit-learn, SciPy |
| Serialization & configuration | joblib, PyYAML, python-box, ensure |
| Interface | Streamlit |
| Development & automation | Git, GitHub, Docker, pytest, GitHub Actions |
| Cloud hosting | Streamlit Community Cloud |

## 10. Limitations and future improvements

- Evaluate on an independent, time-based test set and validate which booking attributes are actually available at the intended prediction time (e.g., assigned room type and booking changes).
- Assess probability calibration and choose a decision threshold based on business costs.
- Expand automated tests to include multiple input cases, invalid inputs, and cloud-runtime compatibility; update the Python baseline.
- Introduce experiment tracking, data/model versioning, CI-gated deployment, monitoring, and drift detection.
- Profile peak memory and concurrent inference before considering production use. Free hosting may sleep or hit resource limits.

## Author

**Rampally Greesha Vaishnavi** — B.Tech Computer Science and Engineering.

[GitHub profile](https://github.com/greeshavaishnavi09)

## License and acknowledgements

The repository code is licensed under the [MIT License](LICENSE). Dataset: [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand); dataset use is subject to its own terms. Thanks to the maintainers of the open-source Python, scikit-learn, Streamlit, and Docker ecosystems.
