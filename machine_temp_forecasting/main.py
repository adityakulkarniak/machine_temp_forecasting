import joblib
import pandas as pd
import numpy as np

def load_model():
    model = joblib.load("models/ridge_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

def predict_temp_10min(features_dict):
    """
    features_dict should contain:
    {
        'temp': ...,
        'vibration': ...,
        'current': ...,
        'hour': ...,
        'dayofweek': ...,
        'day': ...,
        'month': ...,
        'temp_lag_1': ...,
        'temp_lag_2': ...,
        ...
    }
    Feature order must match training!
    """
    model, scaler = load_model()

    df = pd.DataFrame([features_dict])
    df_scaled = scaler.transform(df)

    pred = model.predict(df_scaled)[0]
    return pred
