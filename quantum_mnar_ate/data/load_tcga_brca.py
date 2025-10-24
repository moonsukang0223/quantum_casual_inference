# load_tcga_brca.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_tcga_brca(path="data/tcga_brca_expression.csv", seed=42):
    """
    Load and preprocess TCGA-BRCA dataset.
    Assumes input CSV has columns: 'sample_id', 'treatment', 'outcome', 'gene_0', ..., 'gene_p'
    """
    np.random.seed(seed)

    # Load data
    df = pd.read_csv(path)

    # Extract features and normalize
    gene_cols = [col for col in df.columns if col.startswith("gene_")]
    X = df[gene_cols].values
    X = StandardScaler().fit_transform(X)

    # Treatment: hormone therapy (binary)
    D = df["treatment"].values

    # Outcome: 5-year survival (binary or continuous)
    Y = df["outcome"].values

    # MNAR missingness simulation: outcome-dependent
    tau = np.percentile(Y, 75)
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
    data = load_tcga_brca()
    print(f"Loaded TCGA-BRCA dataset with shape: {data['X'].shape}")
    print(f"Observed samples: {np.sum(data['M'])} / {len(data['M'])}")