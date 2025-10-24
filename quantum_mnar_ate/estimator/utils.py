# utils.py

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def compute_metrics(estimates, true_value):
    """
    Compute Bias, MSE, and MAE for a list of estimates.
    """
    estimates = np.array(estimates)
    bias = np.mean(estimates - true_value)
    mse = mean_squared_error([true_value]*len(estimates), estimates)
    mae = mean_absolute_error([true_value]*len(estimates), estimates)
    return {"Bias": bias, "MSE": mse, "MAE": mae}

def bounded_influence(residuals):
    """
    Apply bounded influence function to residuals.
    """
    a = np.median(np.abs(residuals))
    return np.where(np.abs(residuals) <= a, residuals, a * np.sign(residuals))

def inverse_probability_weights(rho, clip_min=1e-3):
    """
    Compute inverse probability of observation weights.
    """
    rho = np.clip(rho, clip_min, 1.0)
    return 1.0 / rho

def standardize(X):
    """
    Standardize covariates.
    """
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    return scaler.fit_transform(X)