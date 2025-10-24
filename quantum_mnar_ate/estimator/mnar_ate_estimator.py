# mnar_ate_estimator.py

import numpy as np
from sklearn.linear_model import LogisticRegression, ElasticNetCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def estimate_selection_probability(c, m):
    """Estimate P(M=1 | c) using logistic regression."""
    model = LogisticRegression(max_iter=1000)
    model.fit(c, m)
    rho = model.predict_proba(c)[:, 1]
    return rho

def estimate_propensity_score(c, d):
    """Estimate P(D=1 | c) using logistic regression."""
    model = LogisticRegression(max_iter=1000)
    model.fit(c, d)
    pi = model.predict_proba(c)[:, 1]
    return pi

def estimate_outcome_models(c, y, d):
    """Estimate E[Y | D=d, c] using ElasticNet."""
    m0 = ElasticNetCV(cv=5).fit(c[d == 0], y[d == 0])
    m1 = ElasticNetCV(cv=5).fit(c[d == 1], y[d == 1])
    mu0 = m0.predict(c)
    mu1 = m1.predict(c)
    return mu0, mu1

def estimate_mnar_ate(X, D, Y, M=None, latent_dim=10, random_state=42):
    """
    Estimate ATE under MNAR using latent embedding and doubly robust estimator.
    """
    np.random.seed(random_state)

    # Step 1: Latent embedding via PCA (placeholder for VAE)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=latent_dim)
    Z = pca.fit_transform(np.column_stack([Y, D]))  # simplified encoder
    c = Z  # enriched covariate

    # Step 2: Selection model
    if M is None:
        M = np.ones_like(Y)
    rho = estimate_selection_probability(c, M)
    w = 1.0 / np.clip(rho, 1e-3, 1.0)

    # Step 3: Propensity score
    pi = estimate_propensity_score(c, D)

    # Step 4: Outcome models
    mu0, mu1 = estimate_outcome_models(c, Y, D)

    # Step 5: Doubly robust ATE estimator
    dr_term = (
        D * (Y - mu1) / pi +
        mu1 -
        (1 - D) * (Y - mu0) / (1 - pi) -
        mu0
    )
    tau_hat = np.mean(M * w * dr_term)
    return tau_hat