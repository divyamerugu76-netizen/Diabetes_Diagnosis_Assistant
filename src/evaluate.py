"""
src/evaluate.py
Extracts / prints best parameters and score from a fitted GridSearchCV object.
"""

from sklearn.model_selection import GridSearchCV


def get_results(grid: GridSearchCV) -> dict:
    """Return best params and score as a plain dict (used by the API)."""
    return {
        "best_params": grid.best_params_,
        "best_score":  float(grid.best_score_),
    }


def print_results(grid: GridSearchCV) -> None:
    """Print best hyperparameters and silhouette score to stdout."""
    r = get_results(grid)
    print("\n--- Grid Search Results ---")
    print(f"  Best parameters : {r['best_params']}")
    print(f"  Best score      : {r['best_score']:.4f}")
    print("---------------------------\n")