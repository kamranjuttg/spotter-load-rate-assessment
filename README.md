# Spotter load-rate model

Python 3.11. Place train-test.csv, validation.csv and december-chart-inputs.csv in a data directory.

## Setup (Windows)
```
python -m venv .venv
.\.venv\Scripts\python -m pip install "numpy>=1.26,<3"  "pandas>=2,<3" "scikit-learn>=1.5,<2" "matplotlib>=3.8,<4"
.\.venv\Scripts\python train.py --data-dir PATH_TO_DATA --output-dir outputs
```

## Approach
A histogram gradient boosting regressor predicts rate per mile from distance, weight, equipment, coordinates, weekday and annual seasonality. Total rate is the prediction times distance, floored at $1.
December inputs omit coordinates; city coordinates are looked up from the labelled training data. The model does not use quote_signal or market_index.

January-September 2025 trains the holdout models; October 2025 (4,853 rows) is held out by time.
Dollar MAE/RMSE: selected model 141.54/657.98; quote baseline 413.72/798.02.
Quote-residual candidate: 207.19/672.76. Selection uses one holdout; final labels are unavailable.
The selected model is refit on all labelled rows. Outputs: both CSVs and model.joblib.
