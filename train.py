"""Train and evaluate load-rate models; produce assessment predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
def features(df, use_quote):
	f = df[['distance', 'weight', 'pickup_lat', 'pickup_lon', 'delivery_lat', 'delivery_lon']].copy()
	f['equipment'] = df['equipment'].map({'Dry Van': 0, 'Reefer': 1, 'Flatbed': 2})
	dates = pd.to_datetime(df['date'], errors='raise')
	f['weekday'] = dates.dt.dayofweek
	f['sin_year'] = np.sin(2 * np.pi * dates.dt.dayofyear / 365.25)
	f['cos_year'] = np.cos(2 * np.pi * dates.dt.dayofyear / 365.25)
	if use_quote: f[['market_index', 'quote_signal']] = df[['market_index', 'quote_signal']]
	return f
def fit(df, use_quote):
	y = df.posted_rate / df.distance
	if use_quote: y = y - df.quote_signal
	model = HistGradientBoostingRegressor(max_iter=180, random_state=42, early_stopping=False)
	return model.fit(features(df, use_quote), y)
def predict(model, df, use_quote):
	rate = model.predict(features(df, use_quote))
	if use_quote: rate = rate + df.quote_signal
	return np.maximum(1.0, rate * df.distance)
parser = argparse.ArgumentParser()
parser.add_argument('--data-dir', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(args.data_dir / 'train-test.csv')
valid = pd.read_csv(args.data_dir / 'validation.csv')
raw_dec = pd.read_csv(args.data_dir / 'december-chart-inputs.csv')
chart = raw_dec.copy()
for side in ('pickup',  'delivery'):
	cols = [side + '_lat', side + '_lon']
	chart = chart.join(train.groupby(side)[cols].median(), on=side)
a = train[train.date < '2025-10-01']
b = train[train.date >= '2025-10-01']
m = fit(a, True)
c = fit(a, False)
def scores(pred):
	mae = mean_absolute_error(b.posted_rate, pred)
	rmse = mean_squared_error(b.posted_rate, pred) ** 0.5
	return round(mae, 2), round(rmse, 2)
print('October holdout rows:', len(b), flush=True)
print('Quote baseline MAE/RMSE:', scores(b.distance * b.quote_signal), flush=True)
print('Full model MAE/RMSE:', scores(predict(m, b, True)), flush=True)
print('Chart model MAE/RMSE:', scores(predict(c, b, False)), flush=True)
c = fit(train, False)
v = predict(c, valid, False)
d = predict(c, chart, False)
assert len(v) == 12000 and valid.load_id.is_unique
assert np.isfinite(v).all() and np.isfinite(d).all()
result = pd.DataFrame({'load_id': valid.load_id, 'predicted_rate': v})
result.to_csv(args.output_dir / 'validation_predictions.csv', index=False)
december = raw_dec.copy()
december['predicted_rate'] = d
december.to_csv(args.output_dir / 'december_predictions.csv', index=False)
import joblib
joblib.dump(c, args.output_dir / 'model.joblib')
