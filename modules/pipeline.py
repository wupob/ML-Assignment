"""Configurable scikit-learn pipeline: imputation -> scaling -> one-hot -> (PCA) -> model.

A configuration is a plain dict, for example::

    {"imputer": "median", "indicator": True,
     "scaler": "minmax", "feature_range": (0, 1),
     "pca": 0.95, "model": "rf", "model_params": {"max_depth": 8}}
"""
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42

BASE_CFG = {"imputer": "median", "indicator": True,
            "scaler": "minmax", "feature_range": (0, 1), "pca": None}


def build_imputer(cfg):
    ind = cfg.get("indicator", False)
    if cfg["imputer"] == "median":
        return SimpleImputer(strategy="median", add_indicator=ind)
    if cfg["imputer"] == "constant":
        # a large gap = "did not reach / did not set a time in this session"
        return SimpleImputer(strategy="constant", fill_value=cfg.get("fill_value", 10.0),
                             add_indicator=ind)
    if cfg["imputer"] == "knn":
        return KNNImputer(n_neighbors=cfg.get("knn_k", 5), add_indicator=ind)
    raise ValueError(f"unknown imputer: {cfg['imputer']}")


def build_scaler(cfg):
    if cfg["scaler"] == "standard":
        return StandardScaler()
    if cfg["scaler"] == "minmax":
        return MinMaxScaler(feature_range=tuple(cfg.get("feature_range", (0, 1))))
    raise ValueError(f"unknown scaler: {cfg['scaler']}")


def build_preprocessor(cfg, num_cols, cat_cols):
    """Numeric: impute -> scale. Categorical: most-frequent -> one-hot."""
    num_pipe = Pipeline([("imputer", build_imputer(cfg)), ("scaler", build_scaler(cfg))])
    transformers = [("num", num_pipe, list(num_cols))]
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers)          # other columns (e.g. raceId) are dropped


def build_model(name, params=None):
    params = dict(params or {})
    if name == "logreg":
        return LogisticRegression(max_iter=5000, class_weight="balanced", **params)
    if name == "svm":
        return SVC(class_weight="balanced", random_state=RANDOM_STATE, **params)
    if name == "rf":
        p = {"n_estimators": 300, **params}
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE,
                                      n_jobs=-1, **p)
    if name == "mlp":
        p = {"hidden_layer_sizes": (64,), "alpha": 1e-3, "learning_rate_init": 1e-3,
             "early_stopping": True, "validation_fraction": 0.15, "n_iter_no_change": 20,
             "max_iter": 500, "random_state": RANDOM_STATE, **params}
        return MLPClassifier(**p)
    raise ValueError(f"unknown model: {name}")


def build_pipeline(cfg, num_cols, cat_cols):
    steps = [("pre", build_preprocessor(cfg, num_cols, cat_cols))]
    if cfg.get("pca") is not None:
        steps.append(("pca", PCA(n_components=cfg["pca"], svd_solver="full",
                                 random_state=RANDOM_STATE)))
    steps.append(("model", build_model(cfg["model"], cfg.get("model_params"))))
    return Pipeline(steps)


def get_score(pipe, X):
    """Continuous score of the positive class (probability or decision value)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)
