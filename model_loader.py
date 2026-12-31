"""
Model Loading & Version-Safe Fallback Training Module.
Loads serialized .pkl models from models/ and automatically retrains them
from data/*.csv if a scikit-learn / Python version mismatch occurs.
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def train_crop_model(save=True):
    """Train and optionally save the Crop Recommendation Random Forest model."""
    df = pd.read_csv("data/Crop_recommendation.csv")
    X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
    y = df["label"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    if save:
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/crop_model.pkl")
    return model


def train_fertilizer_model(save=True):
    """Train and optionally save the Fertilizer Recommendation model and encoders."""
    df = pd.read_csv("data/Fertilizer Prediction.csv")
    df.columns = df.columns.str.strip()

    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    fertilizer_encoder = LabelEncoder()

    df["Soil_Code"] = soil_encoder.fit_transform(df["Soil Type"].str.strip().str.title())
    df["Crop_Code"] = crop_encoder.fit_transform(df["Crop Type"].str.strip().str.title())
    df["Fertilizer_Code"] = fertilizer_encoder.fit_transform(df["Fertilizer Name"].str.strip())

    features = [
        "Temparature", "Humidity", "Moisture",
        "Soil_Code", "Crop_Code",
        "Nitrogen", "Potassium", "Phosphorous"
    ]
    X_train, _, y_train, _ = train_test_split(
        df[features], df["Fertilizer_Code"], test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    encoders = {
        "soil_encoder": soil_encoder,
        "crop_encoder": crop_encoder,
        "fertilizer_encoder": fertilizer_encoder,
    }

    if save:
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/fertilizer_model.pkl")
        joblib.dump(encoders, "models/fertilizer_encoders.pkl")
    return model, encoders


def train_yield_model(save=True):
    """Train and optionally save the Crop Yield Regressor and encoders."""
    df = pd.read_csv("data/crop_yield.csv")
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Crop", "Season", "State", "Area", "Annual_Rainfall", "Yield"])
    for col in ["Crop", "Season", "State"]:
        df[col] = df[col].astype(str).str.strip().str.title()

    if "Fertilizer" in df.columns:
        df["Fertilizer"] = df["Fertilizer"].fillna(df["Fertilizer"].median())
    if "Pesticide" in df.columns:
        df["Pesticide"] = df["Pesticide"].fillna(df["Pesticide"].median())

    df = df[df["Yield"] <= df["Yield"].quantile(0.995)]

    crop_encoder = LabelEncoder()
    season_encoder = LabelEncoder()
    state_encoder = LabelEncoder()

    df["Crop_Code"] = crop_encoder.fit_transform(df["Crop"])
    df["Season_Code"] = season_encoder.fit_transform(df["Season"])
    df["State_Code"] = state_encoder.fit_transform(df["State"])

    features = [
        "Crop_Code", "Season_Code", "State_Code",
        "Area", "Annual_Rainfall", "Fertilizer", "Pesticide"
    ]
    X_train, _, y_train, _ = train_test_split(
        df[features], df["Yield"], test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=60, max_depth=16, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    encoders = {
        "crop_encoder": crop_encoder,
        "season_encoder": season_encoder,
        "state_encoder": state_encoder,
        "crops": sorted(list(crop_encoder.classes_)),
        "seasons": sorted(list(season_encoder.classes_)),
        "states": sorted(list(state_encoder.classes_)),
    }

    if save:
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/yield_model.pkl")
        joblib.dump(encoders, "models/yield_encoders.pkl")
    return model, encoders


def load_or_train_all():
    """Load saved models or automatically retrain on version mismatch."""
    try:
        crop_m = joblib.load("models/crop_model.pkl")
    except Exception:
        crop_m = train_crop_model()

    try:
        fert_m = joblib.load("models/fertilizer_model.pkl")
        fert_enc = joblib.load("models/fertilizer_encoders.pkl")
    except Exception:
        fert_m, fert_enc = train_fertilizer_model()

    try:
        yield_m = joblib.load("models/yield_model.pkl")
        yield_enc = joblib.load("models/yield_encoders.pkl")
    except Exception:
        yield_m, yield_enc = train_yield_model()

    return crop_m, fert_m, fert_enc, yield_m, yield_enc
