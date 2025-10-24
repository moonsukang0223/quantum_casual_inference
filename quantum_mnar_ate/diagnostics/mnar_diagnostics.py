# mnar_diagnostics.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def correlation_analysis(Y, M):
    """Compute Pearson correlation between outcome and missingness."""
    corr = np.corrcoef(Y, M)[0, 1]
    return corr

def logistic_mnar_test(Y, D, X, M):
    """Fit logistic regression: M ~ Y + D + X"""
    df = pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])])
    df["Y"] = Y
    df["D"] = D
    model = LogisticRegression(max_iter=1000)
    model.fit(df, M)
    pval = roc_auc_score(M, model.predict_proba(df)[:, 1])
    return pval

def visualize_missingness(Y, D, M, title="Missingness Pattern"):
    """Plot heatmap and bar chart of missingness by outcome and treatment."""
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    sns.heatmap(np.vstack([Y, M]), cmap="coolwarm", cbar=False)
    plt.title("Outcome vs Missingness Heatmap")

    plt.subplot(1, 2, 2)
    df = pd.DataFrame({"Y": Y, "D": D, "M": M})
    sns.barplot(x="D", y="M", hue="Y", data=df)
    plt.title("Missingness by Treatment and Outcome")
    plt.tight_layout()
    plt.show()

def sensitivity_analysis(rho, delta=0.05):
    """Perturb selection model and compute bias shift."""
    rho_perturbed = np.clip(rho + delta, 1e-3, 1.0)
    bias_shift = np.mean(1 / rho_perturbed) - np.mean(1 / rho)
    return bias_shift

if __name__ == "__main__":
    # Example usage with simulated or real data
    from data.load_tcga_brca import load_tcga_brca
    data = load_tcga_brca()

    X, D, Y, M = data["X"], data["D"], data["Y"], data["M"]

    corr = correlation_analysis(Y, M)
    pval = logistic_mnar_test(Y, D, X, M)
    bias_shift = sensitivity_analysis(rho=1.0 / np.clip(np.mean(M), 1e-3, 1.0))

    print(f"Correlation(M, Y): {corr:.3f}")
    print(f"Logistic MNAR AUC: {pval:.3f}")
    print(f"Bias shift under perturbation: {bias_shift:.4f}")

    visualize_missingness(Y, D, M)