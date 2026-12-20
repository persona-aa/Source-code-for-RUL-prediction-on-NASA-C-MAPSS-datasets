
import pandas as pd
from train_models import run_experiment

if __name__ == '__main__':
    experiments = [
        ('FD001', 20), 
        ('FD001', 30), 
        ('FD001', 50),
        ('FD002', 20), 
        ('FD002', 30), 
        ('FD002', 50)
    ]

    all_val, all_test, all_val_summary, all_test_summary = [], [], [], []

    for dataset, window in experiments:
        try:
            df, test_df, summary, test_summary = run_experiment(
                dataset, window_size=window, n_seeds=3
            )

            for table in [df, test_df, summary, test_summary]:
                table['dataset'] = dataset
                table['window_size'] = window

            all_val.append(df)
            all_test.append(test_df)
            all_val_summary.append(summary)
            all_test_summary.append(test_summary)

        except Exception as e:
            print(f"ERROR in {dataset}, window={window}: {e}")

    pd.concat(all_val).to_csv('validation_results.csv', index=False)
    pd.concat(all_test).to_csv('test_results.csv', index=False)
    pd.concat(all_val_summary).to_csv('validation_summary.csv')
    pd.concat(all_test_summary).to_csv('test_summary.csv')
