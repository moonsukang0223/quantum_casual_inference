# generate_simulation_data.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import argparse
import os

def generate_data(n=200, p=100, contamination=0.1, mnar=True, seed=42):
    np.random.seed(seed)

    # Step 1: Generate covariates
    X = np.random.normal(0, 1, size=(n, p))

    # Step 2: Treatment assignment
    beta = np.zeros(p)
    beta[:10] = np.random.uniform(0.5, 1.5, size=10)
    logits = X @ beta
    D = np.random.binomial(1, 1 / (1 + np.exp(-logits)))

    # Step 3: Potential outcomes
    alpha_0 = np.zeros(p)
    alpha_1 = np.zeros(p)
    alpha_0[:10] = np.random.uniform(0.5, 1.0, size=10)
    alpha_1[:10] = np.random.uniform(1.0, 2.0, size=10)
    eps = np.random.normal(0, 1, size=n)
    Y0 = X @ alpha_0 + eps
    Y1 = X @ alpha_1 + eps
    Y = np.where(D == 1, Y1, Y0)

    # Step 4: Outlier contamination
    n_outliers = int(contamination * n)
    outlier_idx = np.random.choice(n, n_outliers, replace=False)
    Y[outlier_idx] += np.random.normal(10, 5, size=n_outliers)

    # Step 5: Missingness mechanism
    if mnar:
        tau = np.percentile(Y, 75)
        M = (Y <= tau).astype(int)
    else:
        gamma = np.random.uniform(-1, 1, size=p)
        logits_m = X @ gamma
        M = np.random.binomial(1, 1 / (1 + np.exp(-logits_m)))

    # Step 6: Assemble DataFrame
    df = pd.DataFrame(X, columns=[f'X{i}' for i in range(p)])
    df['D'] = D
    df['Y'] = Y
    df['Y0'] = Y0
    df['Y1'] = Y1
    df['M'] = M

    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="Sample size")
    parser.add_argument("--p", type=int, default=100, help="Number of covariates")
    parser.add_argument("--contamination", type=float, default=0.1, help="Outlier ratio")
    parser.add_argument("--mnar", action="store_true", help="Use MNAR missingness")
    parser.add_argument("--output", type=str, default="simulated_data.csv", help="Output CSV file")
    args = parser.parse_args()

    df = generate_data(n=args.n, p=args.p, contamination=args.contamination, mnar=args.mnar)
    df.to_csv(args.output, index=False)
    print(f"Simulation data saved to {args.output}")