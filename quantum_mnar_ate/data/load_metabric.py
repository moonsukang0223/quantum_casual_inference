# load_metabric.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_metabric(path="data/metabric_clinical_genomic.csv", seed=42):
    """
    Load and preprocess METABRIC dataset.
    Assumes input CSV has columns: 'sample_id', 'treatment', 'outcome', 'feature_0', ..., 'feature_p'
    """
    np.random.seed(seed)

    # Load data
    df = pd.read_csv(path)

    # Extract features and normalize
    feature_cols = [col for col in df.columns if col.startswith("feature_")]
    X = df[feature_cols].values
    X = StandardScaler().fit_transform(X)

    # Treatment: chemotherapy (binary)
    D = df["treatment"].values

    # Outcome: disease-free survival at 3 years (binary or continuous)
    Y = df["outcome"].values

    # MNAR missingness simulation: outcome-dependent
    tau = np.percentile(Y, 70)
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
    data = load_metabric()
    print(f"Loaded METABRIC dataset with shape: {data['X'].shape}")
    print(f"Observed samples: {np.sum(data['M'])} / {len(data['M'])}")