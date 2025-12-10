 Machine Temperature Forecasting (t+10 Minutes Ahead)
Predicting machine temperature 10 minutes into the future using multivariate sensor data (temperature, vibration, current).

This project demonstrates a complete, end-to-end ML pipeline built with clean engineering practices.

 Project Structure
machine_temp_forecasting/
│
├── data/
│   ├── raw/
│   │   └── machine_sensor_raw_30days.csv
│   ├── processed/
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
├── src/
│   ├── main.py
│   ├── model_loader.py
│   └── predict.py
│
├── reports/
│   └── figs/  (plots)
│
├── README.md
└── requirements.txt

 Project Goal

To build a model that can forecast the machine’s temperature 10 minutes into the future based on multivariate sensor inputs:

Temperature

Vibration

Current

Such forecasting enables early detection of overheating and supports machine predictive maintenance.

 Dataset Summary

30 days of 1-minute interval readings

3 numerical sensor inputs

Strong daily cycles

Occasional temperature spikes

Perfect dataset for time-series ML forecasting

 1. Exploratory Data Analysis (EDA)

Key observations:

Temperature shows strong daily sinusoidal cycles

Vibration and current correlate with machine load

Occasional overheating spikes (difficult to forecast)

Data is autocorrelated → lag features are useful

Values missing at random → fixed via time-based interpolation

 2. Preprocessing Steps

✔ Converted timestamp to datetime index
✔ Removed duplicates
✔ Time-based interpolation for missing values
✔ Resampled to ensure continuity
✔ Saved clean dataset → machine_sensor_clean.csv

 3. Feature Engineering

Created features crucial for short-term forecasting:

Time Features

hour

dayofweek

day

month

Lag Features

temp_lag_1, temp_lag_2, temp_lag_5, temp_lag_10

same for vibration & current

Rolling Window Statistics

rollmean_3, rollmean_5, rollmean_10

rollstd_3, rollstd_5, rollstd_10

Difference Features

temp_diff

vibration_diff

current_diff

Target creation (t+10 forecast)
df['temp_target'] = df['temp'].shift(-10)


Saved engineered dataset → machine_sensor_features.csv.

 4. Modeling & Results

We evaluated:

Baseline (Persistence Model)

Predict t+10 = temp(t)

MAE = 1.637

RMSE = 2.185

Ridge Regression (Final Model)

MAE = 1.193

RMSE = 1.575

Best performance

Simple, stable, interpret-able

Captures linear dynamics perfectly

Follows daily cycles with smooth predictions

XGBoost

MAE = 1.203

RMSE = 1.584

Underperformed → system mostly linear

 Key Visualizations
 Actual vs Predicted (Full 30 Days)

Shows Ridge aligns smoothly with true temperature trends.

 Zoomed-in Short Window

Shows minute-level accuracy and noise smoothing.

 Error Plot

Shows most errors within ±3°C; rare spikes correspond to real overheating events.

 Final Conclusion
Ridge Regression is the optimal model for forecasting temperature 10 minutes ahead.
It provides accurate, stable predictions and generalizes well across the 30-day test window.
The system’s behavior is predominantly linear, making Ridge superior to nonlinear models.

 Saved Artifacts

Final model → models/ridge_model.pkl

Scaler → models/scaler.pkl

Full predictions → data/processed/final_ridge_predictions_30days.csv

 Making a Prediction (Example)
from src.predict import predict_temp_10min

prediction = predict_temp_10min({
    "temp": 55.2,
    "vibration": 0.72,
    "current": 8.1,
    "hour": 14,
    "dayofweek": 2,
    "day": 24,
    "month": 1,
    "temp_lag_1": 54.9,
    "temp_lag_2": 55.0,
    ...
})

print("Predicted temperature after 10 minutes:", prediction)

 Installation
pip install -r requirements.txt

 Future Improvements

Add anomaly detection for spikes

Try LSTM or Transformer models

Deploy as REST API