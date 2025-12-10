Machine Temperature Forecasting (t+10)

Predicting machine temperature 10 minutes into the future using multivariate IoT sensor data.

This project implements a complete end-to-end time-series forecasting pipeline using 30 days of machine sensor data.
The forecasting target is temperature 10 minutes ahead (t+10), using the following sensors:

Temperature

Vibration

Current

The project follows a clean, industry-standard ML workflow including EDA, preprocessing, feature engineering, modeling, evaluation, and deployment utilities.

Project Goals

The objective of this project is to build a reliable short-term forecasting model to support:

Overheating prevention

Load and operational planning

Predictive maintenance

Real-time machine monitoring

Project Structure
machine_temp_forecasting/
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
│   └── figs/               # saved plots (optional)
│
├── src/
│   └── main.py             # prediction utility
│
├── requirements.txt
└── README.md


Key Steps and Findings
1. Exploratory Data Analysis

Strong daily temperature cycles

High short-term autocorrelation

Clear seasonality

Occasional nonlinear temperature spikes

Forecast horizon of t+10 minutes is appropriate and predictable

2. Preprocessing

Parsed and indexed timestamps

Interpolated missing values using time-based interpolation

Removed duplicate rows

Exported clean dataset for further processing

3. Feature Engineering

Engineered predictive features to capture temporal and sensor dynamics:

Lag features: 1, 2, 5, 10 minutes

Rolling means and standard deviations: windows of 3, 5, 10

First differences (rate of change)

Temporal features: hour, day, weekday, month

The final dataset contains approximately 40 engineered features.

4. Modeling

Baseline Model (Persistence)

MAE: 1.637

RMSE: 2.185

Ridge Regression (Final Model)

MAE: 1.193

RMSE: 1.575

Ridge Regression provides:

Best performance among tested models

Stable and interpretable predictions

Ability to capture linear behavior and daily cycles

Strong generalization over all 30 test days

XGBoost Results

MAE: 1.203

RMSE: 1.584

XGBoost underperformed compared to Ridge, confirming that the system behaves predominantly linearly and does not benefit from heavy nonlinear modeling.

Final Model Selected: Ridge Regression

Results

Accurate predictions for all 30 days of test data

Strong alignment between actual and predicted temperatures

Low and stable forecasting error

Occasional large errors only during rare sudden temperature spikes, which represent true machine events

Exported predictions file:
data/processed/final_ridge_predictions_30days.csv

Plots and analysis are available inside the notebooks.

Prediction Usage

Example usage from src/main.py:

import joblib
import pandas as pd

def load_model():
    model = joblib.load("models/ridge_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

def predict_temp_10min(features_dict):
    model, scaler = load_model()
    df = pd.DataFrame([features_dict])
    df_scaled = scaler.transform(df)
    return model.predict(df_scaled)[0]


This function returns the predicted temperature 10 minutes into the future.

Installation
pip install -r requirements.txt

Technologies Used

Python

NumPy

Pandas

Scikit-learn

Matplotlib

XGBoost (evaluation only)

Jupyter Notebooks

Author

Aditya Kulkarni
