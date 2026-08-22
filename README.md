<div align="center">

# Titanic Survival Prediction API

**A FastAPI service serving a trained Random Forest classifier**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/LICENSE)

</div>

---

A FastAPI backend that serves a trained **Random Forest classifier** for estimating Titanic passenger survival. The service accepts a small passenger profile, applies the same feature-engineering and one-hot encoding rules used during training, and returns both a binary prediction and a survival probability.

This API powers the companion [Titanic prediction game](https://github.com/LordCrateis/titanic-prediction-game), which turns the model inputs into a choice-driven historical narrative.

## Table of Contents

- [Features](#features)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Model Training Pipeline](#model-training-pipeline)
- [Installation](#installation)
- [Running the API](#running-the-api)
- [API Reference](#api-reference)
- [Integration with the Prediction Game](#integration-with-the-prediction-game)
- [CORS Configuration](#cors-configuration)
- [Deployment](#deployment)
- [Security and Reliability Notes](#security-and-reliability-notes)
- [License](#license)
- [Contributing](#contributing)
- [References](#references)

---

## Features

| Capability | Description |
| --- | --- |
| **Random Forest inference** | Loads the persisted `titanic_rf_final.pkl` artifact and predicts survival with `predict()` and `predict_proba()`. |
| **Reproducible feature engineering** | Recreates age groups, family size, alone/not-alone status, and one-hot encoding at inference time. |
| **Automatic model training** | If the pickle artifact is missing, `app.py` trains a new model from `titanic3_cleaned.csv` before starting the API. |
| **FastAPI service** | Exposes a health endpoint and a typed prediction endpoint with automatic OpenAPI documentation. |
| **Input normalization** | Trims and normalizes sex and embarkation values and clamps age to the range supported by the trained age bins. |
| **Frontend-friendly response** | Returns a binary `survived` value and a numeric `survival_probability` value. |
| **Browser access** | Includes CORS middleware so a separate frontend can call the API directly during development. |

## Technology Stack

Python, FastAPI, Uvicorn, Pydantic, pandas, scikit-learn, Random Forest, pickle, REST API

The exact dependency requirements are listed in [`requirements.txt`](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/requirements.txt). [2]

## Repository Structure

```text
Titanic-prediction-model/
├── app.py                  # Training pipeline and FastAPI application
├── requirements.txt        # Python dependencies
├── titanic3.csv            # Raw Titanic CSV used for the sex lookup
├── titanic3_cleaned.csv    # Cleaned training dataset
├── titanic_rf_final.pkl    # Persisted model, feature columns, and age-bin metadata
├── LICENSE                 # MIT License
└── README.md
```

The repository tracks both the CSV data and the trained pickle artifact. The raw CSV contains additional fields such as `sex`, `cabin`, `boat`, `body`, and `home.dest`; the cleaned CSV used for training contains the reduced modeling fields and does not include `sex`. During training, `sex` is recovered from the raw CSV by joining on passenger `name`.

## Model Training Pipeline

The training logic is implemented in [`app.py`](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/app.py). [1]

### Input data

Training begins with `titanic3_cleaned.csv`. The script creates a synthetic `passengerID` from the row index, then derives the following features:

| Feature | Construction |
| --- | --- |
| `age_group` | Five bins: ages 0–11, 12–18, 19–38, 39–58, and 59 through the maximum observed age. |
| `family_size` | `sibsp + parch + 1`. |
| `is_alone` | `1` when `family_size == 1`, otherwise `0`. |
| `sex` | Joined from `titanic3.csv` using the passenger name. |
| `embarked` | One-hot encoded with `drop_first=True`. |
| `sex` | One-hot encoded with `drop_first=True`. |

The target is `survived`. The columns `name` and `ticket` are removed before training. The feature-column order is saved with the model so inference can reproduce the training matrix exactly.

### Hyperparameter search

The model is a `RandomForestClassifier(random_state=42)` tuned with `GridSearchCV` using five-fold cross-validation and accuracy scoring.

| Parameter | Values searched |
| --- | --- |
| `n_estimators` | `100`, `200`, `300` |
| `max_depth` | `5`, `8`, `12`, `None` |
| `min_samples_split` | `2`, `5`, `10` |
| `min_samples_leaf` | `2`, `4`, `6` |
| `criterion` | `gini`, `entropy` |
| Cross-validation | 5 folds |
| Search scoring | Accuracy |
| Random seed | `42` |
| Parallelism | `n_jobs=-1` |

The code first reserves 20% of the encoded data using `train_test_split(test_size=0.2, random_state=42)`, then runs the grid search on the remaining training partition.

> **No evaluation report yet.** The current repository does not report a held-out accuracy, precision, recall, F1 score, confusion matrix, or feature-importance summary. Add an evaluation step before treating the artifact as a production-quality model.

### Saved artifact

The generated `titanic_rf_final.pkl` file contains a dictionary with:

```python
{
    "model": tuned_random_forest,
    "columns": model_columns,
    "age_bins": bins,
    "age_labels": labels,
}
```

Keeping the model and preprocessing metadata together prevents the API from accidentally using a different feature order or age-binning scheme at inference time.

## Installation

### Prerequisites

Install **Python 3.10 or newer** and make sure `pip` is available. The repository does not require a database, API key, or external service for local operation.

Create and activate a virtual environment:

```bash
git clone https://github.com/LordCrateis/Titanic-prediction-model.git
cd Titanic-prediction-model

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the API

Start the development server from the repository root:

```bash
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

Interactive API documentation is available at:

- [Swagger UI](http://127.0.0.1:8000/docs)
- [ReDoc](http://127.0.0.1:8000/redoc)
- [OpenAPI schema](http://127.0.0.1:8000/openapi.json)

When the service starts, it loads `titanic_rf_final.pkl`. If that file is missing, the application calls `train_and_save_pipeline()` and creates it from `titanic3_cleaned.csv`. For predictable deployments, generate and validate the artifact during a build or training step rather than training implicitly inside the web process.

## API Reference

### `GET /`

Health check for the service:

```bash
curl http://127.0.0.1:8000/
```

Response:

```json
{
  "status": "ok",
  "service": "Titanic Survival Prediction API"
}
```

### `POST /predict`

Predict survival for one passenger.

#### Request body

| Field | Type | Expected values or meaning |
| --- | --- | --- |
| `pclass` | integer | Passenger class: `1`, `2`, or `3`. |
| `age` | number | Passenger age. Values outside the training range are clamped by the API. |
| `sibsp` | integer | Number of siblings or spouses aboard. |
| `parch` | integer | Number of parents or children aboard. |
| `fare` | number | Fare paid. |
| `embarked` | string | Port code: `C`, `Q`, or `S`. Input is normalized to uppercase. |
| `sex` | string | `male` or `female`. Input is normalized to lowercase. |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pclass": 1,
    "age": 24,
    "sibsp": 0,
    "parch": 0,
    "fare": 78.0,
    "embarked": "S",
    "sex": "female"
  }'
```

Example response:

```json
{
  "survived": 1,
  "survival_probability": 0.9234
}
```

The `survived` field is `0` for a predicted deceased outcome and `1` for a predicted survived outcome. The `survival_probability` field is the model's estimated probability for the positive class, rounded to four decimal places.

#### JavaScript example

```javascript
const response = await fetch("http://127.0.0.1:8000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    pclass: 2,
    age: 30,
    sibsp: 1,
    parch: 0,
    fare: 26.0,
    embarked: "S",
    sex: "male",
  }),
});

const prediction = await response.json();
console.log(prediction.survival_probability);
```

## Integration with the Prediction Game

The companion [Titanic prediction game](https://github.com/LordCrateis/titanic-prediction-game) sends a richer client-side feature object to this endpoint. The model API uses the seven documented passenger fields and ignores additional JSON keys by default under Pydantic's standard configuration.

For the game frontend, configure the API base URL without the `/predict` suffix:

```dotenv
VITE_API_URL=https://your-model-api.example.com
```

The game then sends requests to:

```text
POST https://your-model-api.example.com/predict
```

The game expects the `survival_probability` response field and falls back to a browser-side approximation if the API is unreachable.

## CORS Configuration

The current application enables permissive CORS:

```python
allow_origins=["*"]
allow_credentials=True
allow_methods=["*"]
allow_headers=["*"]
```

This is convenient for development but should be tightened before deployment. Replace the wildcard origin with the actual game frontend domain and keep only the methods and headers that the client needs. Because the API does not authenticate callers, unrestricted CORS can allow any website to send prediction requests to the service.

## Deployment

The application is a small FastAPI service and can be deployed to any Python-compatible host that supports a long-running ASGI process.

A typical production command is:

```bash
uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}
```

Deployment checklist:

1. Install the dependencies from `requirements.txt`.
2. Ensure `app.py`, `titanic_rf_final.pkl`, and `titanic3_cleaned.csv` are present in the working directory.
3. Prefer generating the pickle artifact during a controlled build step and validating it before serving traffic.
4. Set the process host to `0.0.0.0` and use the platform-provided `PORT` value when required.
5. Tighten CORS to the deployed game origin.
6. Add request validation, rate limiting, structured logging, and health monitoring for public deployments.
7. Confirm that the frontend's `VITE_API_URL` points to the model service base URL.

## Security and Reliability Notes

> **Pickle deserialization risk.** The service deserializes `titanic_rf_final.pkl` with Python's `pickle` module. Never load a pickle file from an untrusted source, because deserialization can execute arbitrary code. Only deploy artifacts that were generated or inspected in a trusted environment.

The current API returns the raw exception message in a 500 response. For a public deployment, log detailed exceptions server-side and return a generic error message to clients so internal paths and implementation details are not exposed.

The request model documents valid ranges but does not enforce most of them with numeric constraints. Consider adding validation for passenger class, non-negative age, family counts, fare, and allowed categorical values before production use.

The model is trained on historical passenger data and produces statistical estimates. Its output should not be interpreted as a causal explanation, a historical certainty, or a reliable prediction for modern populations.

## License

This project is released under the [MIT License](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/LICENSE). [3]

## Contributing

When changing the model or preprocessing logic, update the training pipeline and inference path together. Any change to feature engineering, one-hot encoding, age bins, or column order requires regenerating `titanic_rf_final.pkl` and validating the API contract.

Recommended additions include a held-out evaluation report, automated tests for preprocessing and prediction responses, a versioned model artifact, environment-based configuration, stricter Pydantic validation, and a dedicated training script separate from the web application.

## References

1. [Titanic model training pipeline and FastAPI application](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/app.py)
2. [Titanic prediction model dependencies](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/requirements.txt)
3. [Titanic prediction model MIT License](https://github.com/LordCrateis/Titanic-prediction-model/blob/main/LICENSE)
