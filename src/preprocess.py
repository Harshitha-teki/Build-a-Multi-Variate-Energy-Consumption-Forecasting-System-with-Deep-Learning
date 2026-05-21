import os
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

def ensure_dirs():
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

def load_from_uci_zip(url, raw_path):
    # try to download and extract, but fall back to synthetic if not available
    try:
        import requests, zipfile, io
        r = requests.get(url, timeout=30)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        for name in z.namelist():
            if name.endswith('.txt') or name.endswith('.csv'):
                z.extract(name, os.path.dirname(raw_path))
                extracted = os.path.join(os.path.dirname(raw_path), name)
                os.replace(extracted, raw_path)
                return raw_path
    except Exception as e:
        logger.warning('Could not download dataset: %s', e)
    return None

def generate_synthetic(raw_path, n_days=30, freq='H'):
    idx = pd.date_range(end=pd.Timestamp.today(), periods=n_days*24, freq=freq)
    np.random.seed(42)
    data = pd.DataFrame({
        'Global_active_power': 0.2 + 0.05*np.sin(np.arange(len(idx))/24*2*np.pi) + 0.02*np.random.randn(len(idx)),
        'Voltage': 230 + 5*np.random.randn(len(idx)),
        'Global_intensity': 10 + 1*np.random.randn(len(idx))
    }, index=idx)
    data.index.name = 'datetime'
    data.to_csv(raw_path)
    return raw_path

def preprocess(raw_file=None, url=None, resample='H', target_col='Global_active_power'):
    ensure_dirs()
    raw_path = raw_file or 'data/raw/household_power_consumption.csv'
    if not os.path.exists(raw_path):
        if url:
            load_from_uci_zip(url, raw_path)
        if not os.path.exists(raw_path):
            logger.info('Generating synthetic data because raw file is missing')
            generate_synthetic(raw_path)

    df = pd.read_csv(raw_path, parse_dates=['datetime'], index_col='datetime')
    # basic cleaning
    df = df.replace('?', np.nan).astype(float)
    # resample
    df = df.resample(resample).mean().interpolate()
    # normalize target with train split later; here save raw processed
    processed_path = os.path.join('data/processed', 'processed.csv')
    df.to_csv(processed_path)
    logger.info('Saved processed data to %s', processed_path)
    return processed_path

if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.INFO)
    preprocess(url=os.environ.get('DATASET_URL'), resample=os.environ.get('RESAMPLE_FREQUENCY', 'H'))
