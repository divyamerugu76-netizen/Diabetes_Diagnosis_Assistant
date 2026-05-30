"""
src/pipeline.py
Builds the sklearn Pipeline and parameter grid for GridSearchCV.
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN

DATA_PATH = "data/diabetic_small.csv"


def build_pipeline() -> Pipeline:
    """
    Construct the preprocessing + clustering pipeline.

    Steps
    -----
    scaler  → StandardScaler
    pca     → PCA (dimensionality reduction)
    DBSCAN  → Density-based clustering
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca',    PCA()),
        ('DBSCAN', DBSCAN()),
    ])


def get_param_grid() -> dict:
    """
    Return the hyperparameter grid for GridSearchCV.
    """
    return {
        'pca__n_components':    [2, 3, 5, 7],
        'DBSCAN__eps':          [0.3, 0.4, 0.5, 0.6, 0.8],
        'DBSCAN__min_samples':  [3, 4, 5, 6],
    }
