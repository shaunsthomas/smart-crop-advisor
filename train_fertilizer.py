import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib


def train_fertilizer_model(save=True):
    """Train the Fertilizer Recommendation Random Forest model and save encoders."""
    print("1. Loading Fertilizer dataset...")
    df = pd.read_csv("data/Fertilizer Prediction.csv")

    # Clean column names (strip trailing spaces like 'Humidity ')
    df.columns = df.columns.str.strip()

    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    fertilizer_encoder = LabelEncoder()

    df["Soil_Code"] = soil_encoder.fit_transform(df["Soil Type"].str.strip().str.title())
    df["Crop_Code"] = crop_encoder.fit_transform(df["Crop Type"].str.strip().str.title())
    df["Fertilizer_Code"] = fertilizer_encoder.fit_transform(df["Fertilizer Name"].str.strip())

    print("   Soil Types recognized:", list(soil_encoder.classes_))
    print("   Fertilizers recognized:", list(fertilizer_encoder.classes_))

    features = [
        "Temparature", "Humidity", "Moisture",
        "Soil_Code", "Crop_Code",
        "Nitrogen", "Potassium", "Phosphorous"
    ]
    X = df[features]
    y = df["Fertilizer_Code"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\n2. Training Random Forest model for Fertilizer...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n3. --> Fertilizer Model Test Accuracy: {accuracy * 100:.2f}%")

    encoder_dict = {
        "soil_encoder": soil_encoder,
        "crop_encoder": crop_encoder,
        "fertilizer_encoder": fertilizer_encoder,
    }

    if save:
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/fertilizer_model.pkl")
        joblib.dump(encoder_dict, "models/fertilizer_encoders.pkl")
        print("\n4. Saved model to: models/fertilizer_model.pkl")
        print("   Saved encoders to: models/fertilizer_encoders.pkl")

    return model, encoder_dict


if __name__ == "__main__":
    train_fertilizer_model()
