import torch
import torch.nn as nn

class LSTMForecast(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        return out

def build_lstm(input_size, hidden_size=64, num_layers=2, dropout=0.2):
    return LSTMForecast(input_size, hidden_size, num_layers, dropout)

# Baseline: XGBoost wrapper
try:
    import xgboost as xgb
except Exception:
    xgb = None

class XGBoostBaseline:
    def __init__(self, params=None):
        if xgb is None:
            raise ImportError('xgboost is not installed')
        self.params = params or {'objective':'reg:squarederror'}
        self.model = None

    def fit(self, X, y):
        dtrain = xgb.DMatrix(X, label=y)
        self.model = xgb.train(self.params, dtrain, num_boost_round=100)

    def predict(self, X):
        dtest = xgb.DMatrix(X)
        return self.model.predict(dtest)
