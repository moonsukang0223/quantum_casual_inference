# load_cptac_gbm.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_cptac_gbm(path="data/cptac_gbm_proteomics.csv", seed=42):
    """
    Load and preprocess CPTAC-GBM dataset.
    Assumes input CSV has columns: 'sample_id', 'treatment', 'outcome', 'protein_0', ..., 'protein_p'
    """
    np.random.seed(seed)

    # Load data
    df = pd.read_csv(path)

    # Extract features and normalize
    protein_cols = [col for col in df.columns if col.startswith("protein_")]
    X = df[protein_cols].values
    X = StandardScaler().fit_transform(X)

    # Treatment: radiation therapy (binary)
    D = df["treatment"].values

    # Outcome: tumor recurrence within 1 year (binary or continuous)
    Y = df["outcome"].values

    # MNAR missingness simulation: outcome-dependent
    tau = np.percentile(Y, 80)
    M = (Y <= tau).astype(int)

    # Return as dictionary
    return {
        "X": X,
        "D": D,
        "Y": Y,
        "M": M,
        "df": df
    }

if __name__ == "__main__":
    data = load_cptac_gbm()
    print(f"Loaded CPTAC-GBM dataset with shape: {data['X'].shape}")
    print(f"Observed samples: {np.sum(data['M'])} / {len(data['M'])}")