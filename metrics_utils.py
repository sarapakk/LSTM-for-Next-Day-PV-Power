

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(y_true, y_pred, hours_per_day=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # 24-hour variants: evaluate only the daylight window 05:00-20:00 (hours 5..20),
    # so the 8 night hours (always 0) do not dilute the metrics and the results are
    # comparable with the 16-hour variants. Data must be ordered day by day, hour 0..23.
    if hours_per_day == 24:
        if y_true.size % 24 != 0:
            raise ValueError("Expected complete 24-hour days to apply the 05:00-20:00 window.")
        y_true = y_true.reshape(-1, 24)[:, 5:21]
        y_pred = y_pred.reshape(-1, 24)[:, 5:21]

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    epsilon = 1e-8
    norm_factor = 605  # 

    # Basic errors
    
    rmse_int = np.sqrt(mean_squared_error(y_true, y_pred))
    mae_int = mean_absolute_error(y_true, y_pred)
    mbe_int = np.mean(y_pred - y_true)
    r2_int = r2_score(y_true, y_pred)

    # 🔹 Normalized metrics
    nrmse = rmse_int / (norm_factor + epsilon)
    nmae = mae_int / (norm_factor + epsilon)
    nmbe = mbe_int / (norm_factor + epsilon)

    # MASE
    if len(y_true) > 1:
        naive_mae = np.mean(np.abs(np.diff(y_true)))
    else:
        naive_mae = 1.0

    mase = mae_int / (naive_mae + epsilon)

    return {
        'RMSE': rmse_int,
        'MAE': mae_int,
        'MBE': mbe_int,
        'R2': r2_int,
        'MASE': mase,
        'nRMSE': nrmse,
        'nMAE': nmae,
        'nMBE': nmbe
    }