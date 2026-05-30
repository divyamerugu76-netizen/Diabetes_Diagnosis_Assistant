"""
src/visualize.py
Plots DBSCAN clustering results on the first two PCA components.
"""

import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV


def plot_clusters(grid: GridSearchCV, df, save_path: str = None) -> None:
    """
    Generate and optionally save a 2-D PCA scatter plot of DBSCAN clusters.

    Parameters
    ----------
    grid      : fitted GridSearchCV object
    df        : preprocessed DataFrame (same used for fitting)
    save_path : if provided, saves the figure to this path
    """
    best = grid.best_estimator_

    scaled  = best.named_steps['scaler'].transform(df)
    pca_x   = best.named_steps['pca'].transform(scaled)
    labels  = best.named_steps['DBSCAN'].fit_predict(pca_x)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        pca_x[:, 0], pca_x[:, 1],
        c=labels, cmap='viridis', s=50, alpha=0.7
    )
    plt.title('DBSCAN Clustering Results (PCA-reduced Data)', fontsize=14)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar(scatter, label='Cluster Label')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved → {save_path}")

    plt.show()
