Machine Temperature Forecasting (t+10)
Predicting Machine Temperature 10 Minutes Into the Future Using Multivariate Sensor Data

This project builds a complete, end-to-end time-series forecasting pipeline using 30 days of machine sensor data.
The goal is to predict temperature 10 minutes ahead using 3 sensors:

Temperature

Vibration

Current

This repo follows a clean, industry-standard ML project structure with:

✔ EDA
✔ Preprocessing
✔ Feature Engineering
✔ Baseline & ML models
✔ Final Ridge model
✔ Prediction utilities
✔ Exported final predictions
✔ Production-ready folder layout

 Project Goal

Predict machine temperature (t+10 minutes) using historical sensor data to support:

overheating detection

load planning

predictive maintenance

real-time monitoring systems

 Project Structure
machine_temp_forecasting/
│
├── data/
│   ├── raw/
│   │   └── machine_sensor_raw_30days.csv
│   └── processed/
│       ├── machine_sensor_clean.csv
│       ├── machine_sensor_features.csv
│       └── final_ridge_predictions_30days.csv
│
├── models/
│   ├── ridge_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_baseline_models.ipynb
│
├── reports/
│   └── figs/     # Saved plots
│
├── src/
│   ├── main.py
│   └── (optional future modules)
│
├── README.md
├── requirements.txt
└── .gitignore

 Key Steps & Findings
1️ Exploratory Data Analysis

Strong daily temperature cycles

Short-term autocorrelation

Clear seasonality

Occasional nonlinear temperature spikes

Target horizon (t+10) is appropriate

2️ Preprocessing

Datetime parsing

Missing value interpolation

Removing duplicates

Saving a clean dataset

3 Feature Engineering

Created meaningful predictive features:

Lag features (1,2,5,10 minutes)

Rolling means & rolling standard deviations

Differences (rate of change)

Temporal features (hour, day, weekday)

Resulting dataset → 40 engineered features

 4 Baseline & ML Modeling
Baseline (Persistence Model)

MAE = 1.637
RMSE = 2.185

Linear Model → Ridge Regression

MAE = 1.193
RMSE = 1.575

✔ Best performing model
✔ Stable
✔ Interpretable
✔ Captures daily cycles
✔ Handles linear structure very well

Why not XGBoost?

XGBoost MAE = 1.203
XGBoost RMSE = 1.584

→ Performs worse than Ridge
→ Confirms system is mostly linear

Final Model Selected → Ridge Regression

 Results
✔ Strong alignment between predicted and actual temperature
✔ Accurate t+10 forecasting for all 30 days
✔ Errors remain low and stable except during rare spike events
Visual Examples

Full 30-day actual vs predicted

Zoomed-in first 500 points

Error over time plot

(Users will see these in the /reports/figs or notebooks.)

 Final Conclusion
Ridge Regression is the optimal model for predicting machine
temperature 10 minutes ahead. It outperforms more complex models
and captures the essential linear patterns of machine behavior.
Sudden spikes represent true machine events, not predictable
patterns, and do not impact day-to-day forecasting accuracy.

 How to Use the Model (Prediction Function)

Inside src/main.py:

import joblib
import pandas as pd

def load_model():
    model = joblib.load("models/ridge_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

def predict_temp_10min(features_dict):
    model, scaler = load_model()
    df = pd.DataFrame([features_dict])
    df_s = scaler.transform(df)
    return model.predict(df_s)[0]

 Installation
pip install -r requirements.txt

 Technologies Used

Python

NumPy

Pandas

Scikit-learn

XGBoost

Matplotlib

Jupyter Notebooks

⭐ Author

Aditya Kulkarni
