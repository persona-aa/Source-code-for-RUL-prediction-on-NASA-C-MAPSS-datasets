import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

WINDOW_SIZE = 30
RUL_CAP = 125
SENSOR_COLS = [f'sensor{i}' for i in range(1, 22)]
SETTING_COLS = ['setting1', 'setting2', 'setting3']
FEATURE_COLS = SETTING_COLS + SENSOR_COLS

DEFAULT_DATA_DIR = r"C:\Users\ColorFul_0\.cache\kagglehub\datasets\palbha\cmapss-jet-engine-simulated-data\versions\1"

def find_cmapss_files(dataset='FD001', data_dir=DEFAULT_DATA_DIR):
    wanted = {
        'train': f'train_{dataset}.txt',
        'test':  f'test_{dataset}.txt',
        'rul':   f'RUL_{dataset}.txt',
    }
    found = {}
    for root, _, files in os.walk(data_dir):
        for key, fname in wanted.items():
            if fname in files and key not in found:
                found[key] = os.path.join(root, fname)
    missing = [k for k in wanted if k not in found]
    if missing:
        raise FileNotFoundError(f"Не найдены файлы для {dataset}: {missing}")
    return found

def load_cmapss(dataset='FD001', data_dir=DEFAULT_DATA_DIR):
    paths = find_cmapss_files(dataset, data_dir)
    train = pd.read_csv(paths['train'], sep=r'\s+', header=None)
    test = pd.read_csv(paths['test'], sep=r'\s+', header=None)
    rul = pd.read_csv(paths['rul'], sep=r'\s+', header=None)

    cols = ['engine_id', 'cycle'] + FEATURE_COLS
    train.columns = cols
    test.columns = cols
    rul.columns = ['RUL']
    return train, test, rul

def compute_train_rul(df):
    max_cycle = df.groupby('engine_id')['cycle'].transform('max')
    df = df.copy()
    df['RUL'] = max_cycle - df['cycle']
    return df

def apply_pwl_clipping(df, cap=RUL_CAP):
    df = df.copy()
    df['RUL'] = df['RUL'].clip(upper=cap)
    return df

def make_windows(df, window_size=WINDOW_SIZE, is_train=True):
    X_list, y_list, engine_ids = [], [], []
    
    for eng_id, group in df.groupby('engine_id'):
        group = group.sort_values('cycle')
        features = group[FEATURE_COLS].values
        
        if is_train and len(features) < window_size:
            continue
            
        if not is_train and len(features) < window_size:
            pad_len = window_size - len(features)
            padding = np.repeat(features[:1], pad_len, axis=0)
            features = np.concatenate([padding, features], axis=0)

        if is_train:
            rul_values = group['RUL'].values
            for start in range(len(features) - window_size + 1):
                end = start + window_size
                X_list.append(features[start:end])
                y_list.append(rul_values[end - 1])
                engine_ids.append(eng_id)
        else:
            X_list.append(features[-window_size:])
            engine_ids.append(eng_id)
            
    X = np.array(X_list)
    engine_ids = np.array(engine_ids)
    y = np.array(y_list) if is_train else None
    return X, y, engine_ids

def fit_scaler(X_train):
    scaler = MinMaxScaler()
    _, _, n_feats = X_train.shape
    scaler.fit(X_train.reshape(-1, n_feats))
    return scaler

def apply_scaler(X, scaler):
    n_samples, n_steps, n_feats = X.shape
    return scaler.transform(X.reshape(-1, n_feats)).reshape(n_samples, n_steps, n_feats)

def split_by_engine(train_df, val_ratio=0.2, seed=42):
    engine_ids = train_df['engine_id'].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)
    n_val = int(len(engine_ids) * val_ratio)
    val_ids = engine_ids[:n_val]
    train_ids = engine_ids[n_val:]
    train_part = train_df[train_df['engine_id'].isin(train_ids)].copy()
    val_part = train_df[train_df['engine_id'].isin(val_ids)].copy()
    return train_part, val_part

def prepare_dataset(dataset='FD001', window_size=WINDOW_SIZE, data_dir=DEFAULT_DATA_DIR):
    train, test, rul = load_cmapss(dataset, data_dir)
    train = compute_train_rul(train)
    train = apply_pwl_clipping(train, RUL_CAP)
    train_part, val_part = split_by_engine(train)

    X_train, y_train, _ = make_windows(train_part, window_size, is_train=True)
    X_val, y_val, _ = make_windows(val_part, window_size, is_train=True)
    
    X_test, _, test_engine_ids = make_windows(test, window_size, is_train=False)

    scaler = fit_scaler(X_train)
    X_train = apply_scaler(X_train, scaler)
    X_val = apply_scaler(X_val, scaler)
    X_test = apply_scaler(X_test, scaler)

    y_test_all = rul['RUL'].values
    y_test = np.clip(y_test_all[test_engine_ids - 1], 0, RUL_CAP)

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'test_engine_ids': test_engine_ids,
        'scaler': scaler,}