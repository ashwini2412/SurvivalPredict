"""Training module.

Converts the training workflow of 02_model_training.ipynb into reusable
functions: baseline cross-validation, GridSearchCV / RandomizedSearchCV
hyperparameter tuning and best-model selection. The Streamlit application
does not call this module at run time - it loads the saved artifacts - but
the module is kept so the pipeline can be reproduced end to end.
"""

import time

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from config import CV_FOLDS, RANDOM_STATE, SCORING_METRICS

SCORING = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score),
    "roc_auc": make_scorer(roc_auc_score),
}


def build_models() -> dict:
    """Baseline model zoo, identical to notebook 02."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss"),
    }


def search_spaces() -> dict:
    """Hyperparameter search spaces per model, identical to notebook 02.

    Returns a mapping of model name to (estimator, param_grid, kind, n_iter)
    where kind is "grid" for GridSearchCV and "random" for RandomizedSearchCV.
    """
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {"C": [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 100],
             "solver": ["liblinear", "lbfgs", "saga"]},
            "grid", None,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [3, 4, 5, 6, 8, 10, None],
             "min_samples_split": [2, 5, 10, 20],
             "min_samples_leaf": [1, 2, 5, 10],
             "criterion": ["gini", "entropy"]},
            "grid", None,
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": list(range(3, 32, 2)),
             "weights": ["uniform", "distance"],
             "p": [1, 2],
             "metric": ["euclidean", "manhattan", "minkowski"]},
            "grid", None,
        ),
        "SVM": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {"C": [0.1, 0.5, 1, 5, 10, 50],
             "kernel": ["rbf", "linear"],
             "gamma": ["scale", "auto", 0.01, 0.1]},
            "grid", None,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [100, 200, 400, 600],
             "max_depth": [3, 5, 8, 12, None],
             "min_samples_split": [2, 5, 10],
             "min_samples_leaf": [1, 2, 4],
             "max_features": ["sqrt", "log2", 0.5],
             "bootstrap": [True, False]},
            "random", 30,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [100, 200, 300, 500],
             "learning_rate": [0.01, 0.05, 0.1, 0.2],
             "max_depth": [2, 3, 4, 5],
             "subsample": [0.7, 0.85, 1.0],
             "min_samples_leaf": [1, 3, 5]},
            "random", 30,
        ),
        "XGBoost": (
            XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss"),
            {"n_estimators": [100, 200, 400, 600],
             "learning_rate": [0.01, 0.05, 0.1, 0.2],
             "max_depth": [2, 3, 4, 5, 6],
             "min_child_weight": [1, 3, 5],
             "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.7, 0.85, 1.0],
             "gamma": [0, 0.1, 0.5],
             "reg_lambda": [0.5, 1, 2]},
            "random", 30,
        ),
    }


def cross_validate_baselines(X_train, y_train, cv=None) -> pd.DataFrame:
    """Evaluate every baseline model with stratified cross-validation."""
    cv = cv or StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in build_models().items():
        start = time.perf_counter()
        result = cross_validate(model, X_train, y_train, cv=cv,
                                scoring=SCORING_METRICS, n_jobs=-1)
        rows.append({
            "Model": name,
            **{m: result[f"test_{m}"].mean() for m in SCORING_METRICS},
            "std_accuracy": result["test_accuracy"].std(),
            "fit_time_sec": result["fit_time"].mean(),
            "total_cv_sec": time.perf_counter() - start,
        })
    return pd.DataFrame(rows).set_index("Model")


def tune_all_models(X_train, y_train, cv=None) -> tuple[pd.DataFrame, dict, dict]:
    """Run every hyperparameter search and return (results, estimators, params)."""
    cv = cv or StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, estimators, params = [], {}, {}

    for name, (estimator, grid, kind, n_iter) in search_spaces().items():
        start = time.perf_counter()
        if kind == "grid":
            search = GridSearchCV(estimator, grid, scoring=SCORING_METRICS,
                                  refit="accuracy", cv=cv, n_jobs=-1)
        else:
            search = RandomizedSearchCV(estimator, grid, n_iter=n_iter,
                                        scoring=SCORING_METRICS, refit="accuracy",
                                        cv=cv, n_jobs=-1, random_state=RANDOM_STATE)
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        index = search.best_index_
        results = search.cv_results_
        rows.append({
            "Model": name,
            **{m: results[f"mean_test_{m}"][index] for m in SCORING_METRICS},
            "std_accuracy": results["std_test_accuracy"][index],
            "mean_fit_time_sec": results["mean_fit_time"][index],
            "tuning_time_sec": elapsed,
        })
        estimators[name] = search.best_estimator_
        params[name] = search.best_params_

    return pd.DataFrame(rows).set_index("Model"), estimators, params


def select_best_model(results: pd.DataFrame) -> str:
    """Select the model with the highest mean cross-validated accuracy."""
    return results["accuracy"].idxmax()
