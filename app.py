import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. TRAIN AND SAVE YOUR EXACT PIPELINE
# ==========================================

def train_and_save_pipeline():
    # Load data
    df = pd.read_csv("titanic3_cleaned.csv")
    df["passengerID"] = df.index + 1

    # Feature engineering
    bins = [0, 12, 19, 39, 59, df['age'].max() + 1]
    labels = [1, 2, 3, 4, 5]
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False).astype(int)

    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    sex_lookup = pd.read_csv("titanic3.csv")[["name", "sex"]].drop_duplicates(subset="name")
    df = df.merge(sex_lookup, on="name", how="left")

    y = df["survived"]
    X = df.drop(columns=["survived", "name", "ticket"])
    X_encoded = pd.get_dummies(X, columns=["embarked", "sex"], drop_first=True)
    model_columns = X_encoded.columns.tolist()

    X_train, _, y_train, _ = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )

    # Use the grid search parameters you calculated
    rf_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 8, 12, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [2, 4, 6],
        "criterion": ["gini", "entropy"]
    }

    tuner = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=rf_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )
    tuner.fit(X_train, y_train)

    # Save everything needed for inference
    payload = {
        "model": tuner.best_estimator_,
        "columns": model_columns,
        "age_bins": bins,
        "age_labels": labels
    }

    with open("titanic_rf_final.pkl", "wb") as f:
        pickle.dump(payload, f)
    print("Exact Random Forest pipeline saved successfully.")


# Run training once to dump the pickle artifact if it's missing
if not os.path.exists("titanic_rf_final.pkl"):
    train_and_save_pipeline()

# ==========================================
# 2. FASTAPI APPLICATION DEFINITION
# ==========================================

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Production pipeline utilizing the custom-binned Tuned Random Forest model.",
    version="1.0.0"
)

# Allow the deployed game frontend (and local dev) to call this API from the browser.
# Tighten allow_origins to your actual game domain once it's deployed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Titanic Survival Prediction API"}


# Load saved pipeline globally
with open("titanic_rf_final.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model"]
expected_columns = saved_data["columns"]
age_bins = saved_data["age_bins"]
age_labels = saved_data["age_labels"]


# Request Input Schema
class PassengerInput(BaseModel):
    pclass: int = Field(..., description="Passenger Class (1, 2, or 3)", example=3)
    age: float = Field(..., description="Age of the passenger", example=22.0)
    sibsp: int = Field(..., description="Number of siblings/spouses aboard", example=1)
    parch: int = Field(..., description="Number of parents/children aboard", example=0)
    fare: float = Field(..., description="Fare price paid", example=7.25)
    embarked: str = Field(..., description="Port of Embarkation (C, Q, or S)", example="S")
    sex: str = Field(..., description="Gender (male or female)", example="female")


# Response Output Schema
class PredictionOutput(BaseModel):
    survived: int = Field(..., description="Predicted survival outcome (0 = Deceased, 1 = Survived)")
    survival_probability: float = Field(..., description="Estimated probability score of survival")


@app.post("/predict", response_model=PredictionOutput)
def predict_survival(passenger: PassengerInput):
    try:
        # Clamp age to the range the model's bins were trained on, so ages
        # outside the original training data (e.g. very old passengers)
        # don't fall outside pd.cut's bin edges and produce NaN.
        min_age_bin, max_age_bin = age_bins[0], age_bins[-1]
        safe_age = min(max(passenger.age, min_age_bin), max_age_bin - 0.01)

        # Normalize casing so "Male"/"MALE"/"S "/etc. still map to the
        # same dummy columns the model was trained on.
        safe_sex = passenger.sex.strip().lower()
        safe_embarked = passenger.embarked.strip().upper()

        # Construct raw incoming row
        raw_data = {
            "pclass": [passenger.pclass],
            "age": [safe_age],
            "sibsp": [passenger.sibsp],
            "parch": [passenger.parch],
            "fare": [passenger.fare],
            "embarked": [safe_embarked],
            "sex": [safe_sex],
            "passengerID": [9999]  # Synthetic placeholder ID for single query pipeline execution
        }
        input_df = pd.DataFrame(raw_data)

        # Apply your exact feature engineering rules
        input_df['age_group'] = pd.cut(input_df['age'], bins=age_bins, labels=age_labels, right=False).astype(int)
        input_df["family_size"] = input_df["sibsp"] + input_df["parch"] + 1
        input_df["is_alone"] = (input_df["family_size"] == 1).astype(int)

        # Apply One-Hot dummy encoding configuration
        input_df = pd.get_dummies(input_df, columns=["embarked", "sex"], drop_first=True)

        # Build structural alignment array to perfectly match the training matrix columns
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Enforce column sorting sequence
        input_df = input_df[expected_columns]

        # Inferences
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        return {
            "survived": prediction,
            "survival_probability": round(probability, 4)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Endpoint Execution Error: {str(e)}")