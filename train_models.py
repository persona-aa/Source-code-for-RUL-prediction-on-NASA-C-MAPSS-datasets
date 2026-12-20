
import time
import copy
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from threadpoolctl import threadpool_limits
from preprocess import prepare_dataset, RUL_CAP

torch.set_num_threads(1)

def nasa_score(y_true, y_pred):
    d = y_pred - y_true
    score = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(score))

def evaluate(y_true, y_pred):
    return {
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'NASA': nasa_score(y_true, y_pred)
    }

def flatten_windows(X):
    return X.reshape(X.shape[0], -1)

def train_ridge(X_train, y_train, X_val, y_val):
    with threadpool_limits(limits=1):
        model = Ridge(alpha=1.0)
        model.fit(flatten_windows(X_train), y_train)
        pred = model.predict(flatten_windows(X_val))
    return model, pred

def train_xgboost(X_train, y_train, X_val, y_val, seed=42):
    model = XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=seed, n_jobs=1, verbosity=0, tree_method='hist'
    )
    model.fit(
        flatten_windows(X_train), y_train,
        eval_set=[(flatten_windows(X_val), y_val)],
        verbose=False
    )
    return model, model.predict(flatten_windows(X_val))

class RNNRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=32, cell='gru'):
        super().__init__()
        if cell == 'gru':
            self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)
        else:
            self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

def train_rnn(X_train, y_train, X_val, y_val, cell='gru', hidden=32, epochs=30, batch_size=64, lr=1e-3, seed=42, verbose=True):
    torch.manual_seed(seed)
    device = torch.device('cpu')
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    X_v = torch.tensor(X_val, dtype=torch.float32)
    model = RNNRegressor(X_train.shape[2], hidden, cell).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    best_rmse = float('inf')
    best_state = None
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred_val = model(X_v).numpy()
        rmse = np.sqrt(mean_squared_error(y_val, pred_val))
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val = model(X_v).numpy()
    return model, pred_val

def measure_latency(model, X_sample, kind='sklearn', n_runs=1000):
    x = X_sample[0:1]
    if kind == 'sklearn':
        x_input = flatten_windows(x)
        predict = lambda: model.predict(x_input)
    else:
        model = model.cpu()
        model.eval()
        x_input = torch.tensor(x, dtype=torch.float32)
        predict = lambda: model(x_input)
    times = []
    with threadpool_limits(limits=1):
        with torch.inference_mode():
            for _ in range(50):
                predict()
            for _ in range(n_runs):
                t0 = time.perf_counter()
                predict()
                times.append((time.perf_counter() - t0) * 1000)
    return times

def evaluate_on_test_set(model, X_test, y_test, kind='sklearn'):
    if kind == 'sklearn':
        with threadpool_limits(limits=1):
            preds = model.predict(flatten_windows(X_test))
    else:
        model = model.cpu()
        model.eval()
        X_t = torch.tensor(X_test, dtype=torch.float32)
        with torch.inference_mode():
            preds = model(X_t).numpy()
    preds = np.clip(preds, 0, RUL_CAP)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    d = preds - y_test
    score = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return {'RMSE': rmse, 'MAE': mae, 'NASA': float(np.sum(score))}

def run_experiment(dataset='FD001', window_size=30, n_seeds=3):
    print(f"\n{dataset}, window={window_size}")
    data = prepare_dataset(dataset, window_size)
    X_train, y_train = data['X_train'], data['y_train']
    X_val, y_val = data['X_val'], data['y_val']
    X_test, y_test = data['X_test'], data['y_test']
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    results = []
    latency_results = []

    print("\nRidge")
    model, pred = train_ridge(X_train, y_train, X_val, y_val)
    m = evaluate(y_val, pred)
    results.append({'model': 'Ridge', 'seed': 0, **m})
    ridge_times = measure_latency(model, X_val, 'sklearn')
    latency_results.append({
        'model': 'Ridge',
        'latency_median': float(np.median(ridge_times)),
        'latency_p95': float(np.percentile(ridge_times, 95))
    })
    print(f"RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")

    print("\nXGBoost")
    xgb_all_times = []
    for seed in range(n_seeds):
        model, pred = train_xgboost(X_train, y_train, X_val, y_val, seed=seed)
        m = evaluate(y_val, pred)
        results.append({'model': 'XGBoost', 'seed': seed, **m})
        xgb_all_times.extend(measure_latency(model, X_val, 'sklearn'))
        print(f"seed {seed+1}/{n_seeds}: RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")
    latency_results.append({
        'model': 'XGBoost',
        'latency_median': float(np.median(xgb_all_times)),
        'latency_p95': float(np.percentile(xgb_all_times, 95))
    })

    print("\nGRU")
    gru_all_times = []
    for seed in range(n_seeds):
        model, pred = train_rnn(X_train, y_train, X_val, y_val, cell='gru', seed=seed, verbose=False)
        m = evaluate(y_val, pred)
        results.append({'model': 'GRU', 'seed': seed, 'params': sum(p.numel() for p in model.parameters()), **m})
        gru_all_times.extend(measure_latency(model, X_val, 'torch'))
        print(f"seed {seed+1}/{n_seeds}: RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")
    latency_results.append({
        'model': 'GRU',
        'latency_median': float(np.median(gru_all_times)),
        'latency_p95': float(np.percentile(gru_all_times, 95))
    })

    print("\nLSTM")
    lstm_all_times = []
    for seed in range(n_seeds):
        model, pred = train_rnn(X_train, y_train, X_val, y_val, cell='lstm', seed=seed, verbose=False)
        m = evaluate(y_val, pred)
        results.append({'model': 'LSTM', 'seed': seed, 'params': sum(p.numel() for p in model.parameters()), **m})
        lstm_all_times.extend(measure_latency(model, X_val, 'torch'))
        print(f"seed {seed+1}/{n_seeds}: RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")
    latency_results.append({
        'model': 'LSTM',
        'latency_median': float(np.median(lstm_all_times)),
        'latency_p95': float(np.percentile(lstm_all_times, 95))
    })

    df = pd.DataFrame(results)
    summary = df.groupby('model').agg({
        'RMSE': ['mean', 'std'],
        'MAE': ['mean', 'std'],
        'NASA': ['mean', 'std']
    }).round(2)
    for metric in ['RMSE', 'MAE', 'NASA']:
        summary.loc['Ridge', (metric, 'std')] = 0.0
    lat_df = pd.DataFrame(latency_results).set_index('model')
    summary['latency_median'] = lat_df['latency_median']
    summary['latency_p95'] = lat_df['latency_p95']
    print("\nVALIDATION SUMMARY")
    print(summary)

    print("\nOfficial Test Set Evaluation")
    test_results = []

    ridge_model, _ = train_ridge(X_train, y_train, X_val, y_val)
    m = evaluate_on_test_set(ridge_model, X_test, y_test, 'sklearn')
    test_results.append({'model': 'Ridge', 'seed': 0, **m})
    print(f"Ridge: Test RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")

    for seed in range(n_seeds):
        xgb_model, _ = train_xgboost(X_train, y_train, X_val, y_val, seed=seed)
        m = evaluate_on_test_set(xgb_model, X_test, y_test, 'sklearn')
        test_results.append({'model': 'XGBoost', 'seed': seed, **m})
        print(f"XGBoost seed {seed+1}/{n_seeds}: Test RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")

    for cell in ['gru', 'lstm']:
        for seed in range(n_seeds):
            rnn_model, _ = train_rnn(X_train, y_train, X_val, y_val, cell=cell, seed=seed, verbose=False)
            m = evaluate_on_test_set(rnn_model, X_test, y_test, 'torch')
            test_results.append({'model': cell.upper(), 'seed': seed, **m})
            print(f"{cell.upper()} seed {seed+1}/{n_seeds}: Test RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} NASA={m['NASA']:.1f}")

    test_df = pd.DataFrame(test_results)
    test_summary = test_df.groupby('model').agg({
        'RMSE': ['mean', 'std'],
        'MAE': ['mean', 'std'],
        'NASA': ['mean', 'std']
    }).round(2)
    for metric in ['RMSE', 'MAE', 'NASA']:
        test_summary.loc['Ridge', (metric, 'std')] = 0.0

    print("\nTEST SET SUMMARY (mean ± std)")
    for model_name, row in test_summary.iterrows():
        print(f"\n{model_name}")
        for metric in ['RMSE', 'MAE', 'NASA']:   
            print(f"{metric}: {row[(metric, 'mean')]:.2f} ± {row[(metric, 'std')]:.2f}")

    return df, test_df, summary, test_summary

if __name__ == '__main__':
    all_results = {}
    for dataset in ['FD001', 'FD002']:
        for window_size in [20, 30, 50]:
            key = f'{dataset}_w{window_size}'
            df, test_df, summary, test_summary = run_experiment(
                dataset=dataset,
                window_size=window_size,
                n_seeds=3
            )
            all_results[key] = {
                'validation': summary,
                'test': test_summary
            }
    validation_tables = []
    test_tables = []
    for key, values in all_results.items():
        val = values['validation'].copy()
        val['configuration'] = key
        validation_tables.append(val)
        test = values['test'].copy()
        test['configuration'] = key
        test_tables.append(test)
    pd.concat(validation_tables).to_csv('all_validation_results.csv')
    pd.concat(test_tables).to_csv('all_test_results.csv')
