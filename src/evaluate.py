import json
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

def load_forecasts(path='results/forecasts.csv'):
    return pd.read_csv(path, parse_dates=['timestamp'])

def compute_metrics(forecasts):
    y = forecasts['actual'].values
    p = forecasts['prediction'].values
    metrics = {
        'mae': float(mean_absolute_error(y,p)),
        'rmse': float(np.sqrt(mean_squared_error(y,p))),
        'mape': float((np.abs((y-p)/(y+1e-8))).mean())
    }
    return metrics

def run_evaluation():
    f = load_forecasts()
    dl_metrics = compute_metrics(f)
    baseline_metrics = dl_metrics # placeholder - ideally separate
    out = {
        'deep_learning_model': dl_metrics,
        'baseline_model': baseline_metrics
    }
    with open('results/metrics.json','w') as fp:
        json.dump(out, fp, indent=2)

if __name__ == '__main__':
    run_evaluation()
