"""Built-in scikit-learn estimator catalogue.

Originally ``src/models/classification.py`` (+ ``regression.py`` / ``clustering.py``), which exposed
``get_*_models()`` dictionaries and unused ``train_*`` helpers. All original estimators are kept here
(LogisticRegression, SVC, RandomForestClassifier, LinearRegression, DecisionTreeRegressor, KMeans);
the ``train_*`` helpers were removed because training now goes through ``SklearnAdapter.fit``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

from mpa.engine.types import Task


@dataclass(frozen=True)
class SkEntry:
    key: str
    path: str  # "module:Class"
    task: Task
    description: str
    default_params: dict[str, Any] = field(default_factory=dict)
    iterative: bool = False  # supports partial_fit epoch training
    transductive: bool = False  # clustering without .predict (labels only for fitted rows)

    def cls(self) -> type:
        module, name = self.path.split(":")
        cls: type = getattr(import_module(module), name)
        return cls


C, R, K = Task.CLASSIFICATION, Task.REGRESSION, Task.CLUSTERING

CATALOGUE: dict[str, SkEntry] = {
    e.key: e
    for e in [
        # --- classification
        SkEntry(
            "LogisticRegression",
            "sklearn.linear_model:LogisticRegression",
            C,
            "Linear model with logistic loss.",
            {"max_iter": 1000},
        ),
        SkEntry(
            "SVC",
            "sklearn.svm:SVC",
            C,
            "Kernel support vector classifier (set probability=true for AUC metrics).",
        ),
        SkEntry(
            "RandomForestClassifier", "sklearn.ensemble:RandomForestClassifier", C, "Bagged decision trees."
        ),
        SkEntry(
            "ExtraTreesClassifier", "sklearn.ensemble:ExtraTreesClassifier", C, "Extremely randomised trees."
        ),
        SkEntry(
            "GradientBoostingClassifier",
            "sklearn.ensemble:GradientBoostingClassifier",
            C,
            "Gradient boosted trees.",
        ),
        SkEntry(
            "HistGradientBoostingClassifier",
            "sklearn.ensemble:HistGradientBoostingClassifier",
            C,
            "Histogram gradient boosting (fast on large tabular data).",
        ),
        SkEntry("DecisionTreeClassifier", "sklearn.tree:DecisionTreeClassifier", C, "Single CART tree."),
        SkEntry(
            "KNeighborsClassifier", "sklearn.neighbors:KNeighborsClassifier", C, "k-nearest neighbours vote."
        ),
        SkEntry("GaussianNB", "sklearn.naive_bayes:GaussianNB", C, "Gaussian naive Bayes."),
        SkEntry(
            "SGDClassifier",
            "sklearn.linear_model:SGDClassifier",
            C,
            "Linear model trained by SGD; supports epoch training.",
            {"loss": "log_loss"},
            iterative=True,
        ),
        SkEntry(
            "MLPClassifier",
            "sklearn.neural_network:MLPClassifier",
            C,
            "Multi-layer perceptron; supports epoch training.",
            {"hidden_layer_sizes": [64, 32]},
            iterative=True,
        ),
        # --- regression
        SkEntry("LinearRegression", "sklearn.linear_model:LinearRegression", R, "Ordinary least squares."),
        SkEntry("Ridge", "sklearn.linear_model:Ridge", R, "L2-regularised least squares."),
        SkEntry("Lasso", "sklearn.linear_model:Lasso", R, "L1-regularised least squares."),
        SkEntry(
            "DecisionTreeRegressor", "sklearn.tree:DecisionTreeRegressor", R, "Single CART regression tree."
        ),
        SkEntry(
            "RandomForestRegressor", "sklearn.ensemble:RandomForestRegressor", R, "Bagged regression trees."
        ),
        SkEntry(
            "GradientBoostingRegressor",
            "sklearn.ensemble:GradientBoostingRegressor",
            R,
            "Gradient boosted trees.",
        ),
        SkEntry(
            "HistGradientBoostingRegressor",
            "sklearn.ensemble:HistGradientBoostingRegressor",
            R,
            "Histogram gradient boosting.",
        ),
        SkEntry(
            "KNeighborsRegressor", "sklearn.neighbors:KNeighborsRegressor", R, "k-nearest neighbours mean."
        ),
        SkEntry("SVR", "sklearn.svm:SVR", R, "Kernel support vector regression."),
        SkEntry(
            "SGDRegressor",
            "sklearn.linear_model:SGDRegressor",
            R,
            "Linear regression by SGD; epoch training.",
            iterative=True,
        ),
        SkEntry(
            "MLPRegressor",
            "sklearn.neural_network:MLPRegressor",
            R,
            "Multi-layer perceptron regressor.",
            {"hidden_layer_sizes": [64, 32]},
            iterative=True,
        ),
        # --- clustering
        SkEntry("KMeans", "sklearn.cluster:KMeans", K, "Lloyd k-means.", {"n_clusters": 3}),
        SkEntry(
            "MiniBatchKMeans",
            "sklearn.cluster:MiniBatchKMeans",
            K,
            "Mini-batch k-means; epoch training.",
            {"n_clusters": 3},
            iterative=True,
        ),
        SkEntry(
            "GaussianMixture",
            "sklearn.mixture:GaussianMixture",
            K,
            "Gaussian mixture model.",
            {"n_components": 3},
        ),
        SkEntry(
            "AgglomerativeClustering",
            "sklearn.cluster:AgglomerativeClustering",
            K,
            "Hierarchical clustering (transductive: evaluated on the rows it was fitted on).",
            {"n_clusters": 3},
            transductive=True,
        ),
    ]
}


# ---- original public API, kept for backward compatibility -----------------------------------------
def get_classification_models() -> dict[str, type]:
    """Original mapping used by the legacy pipeline (names unchanged)."""
    return {
        "LogisticRegression": CATALOGUE["LogisticRegression"].cls(),
        "SVM": CATALOGUE["SVC"].cls(),
        "RandomForest": CATALOGUE["RandomForestClassifier"].cls(),
    }


def get_regression_models() -> dict[str, type]:
    return {
        "LinearRegression": CATALOGUE["LinearRegression"].cls(),
        "DecisionTree": CATALOGUE["DecisionTreeRegressor"].cls(),
    }


def get_clustering_models() -> dict[str, type]:
    return {"KMeans": CATALOGUE["KMeans"].cls()}
