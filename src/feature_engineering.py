import os
import pandas as pd

def create_features(df, target_col='Global_active_power', lags=[1,24,168], rolling_windows=[24]):
    df = df.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month

    for lag in lags:
        df[f'lag_{lag}'] = df[target_col].shift(lag)

    for w in rolling_windows:
        df[f'roll_mean_{w}'] = df[target_col].rolling(window=w, min_periods=1).mean()
        df[f'roll_std_{w}'] = df[target_col].rolling(window=w, min_periods=1).std().fillna(0)

    df = df.dropna()
    return df

def run_feature_engineering(processed_path='data/processed/processed.csv'):
    os.makedirs('data/processed', exist_ok=True)
    df = pd.read_csv(processed_path, parse_dates=['datetime'], index_col='datetime')
    df = create_features(df)
    out = 'data/processed/featurized.csv'
    df.to_csv(out)
    return out

if __name__ == '__main__':
    print('Running feature engineering...')
    run_feature_engineering()
