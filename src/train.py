"""
src/train.py
Custom silhouette scorer for DBSCAN and GridSearchCV runner.
"""

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


def clustering_scores(estimator: Pipeline, x) -> float:
    """
    Custom scorer: silhouette score on non-noise DBSCAN points.

    Returns -1 if fewer than 2 effective clusters are found.
    """
    scaled = estimator.named_steps['scaler'].transform(x)
    pca_x  = estimator.named_steps['pca'].transform(scaled)
    labels = estimator.named_steps['DBSCAN'].fit_predict(pca_x)

    non_noise = labels[labels != -1]
    n_clusters = len(np.unique(non_noise))

    if n_clusters < 2:
        return -1.0

    if -1 in labels:
        mask = labels != -1
        return silhouette_score(pca_x[mask], labels[mask])

    return silhouette_score(pca_x, labels)


def run_grid_search(pipeline: Pipeline, param_grid: dict, df) -> GridSearchCV:
    """
    Run GridSearchCV with the custom clustering scorer.

    Parameters
    ----------
    pipeline   : sklearn Pipeline
    param_grid : dict of hyperparameters
    df         : preprocessed DataFrame

    Returns
    -------
    Fitted GridSearchCV object
    """
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=clustering_scores,
        cv=3,
    )
    grid.fit(df)
    return grid