"""End-to-end pipeline runner.

Reproduces the full workflow of the three notebooks from the raw Titanic
dataset:

1. Preprocessing (01): feature engineering, stratified split, fitting the
   preprocessor on the training partition, saving model-ready matrices.
2. Training (02): baseline cross-validation, GridSearchCV / RandomizedSearchCV
   tuning, best-model selection, artifact saving.
3. Evaluation (03): independent test-set evaluation of the saved model.

Usage:
    python -m titanic.run_pipeline --data Titanic-Dataset.csv
    python -m titanic.run_pipeline --data Titanic-Dataset.csv --skip-tuning
"""

import argparse
import json
import time

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from titanic import config
from titanic.evaluation import evaluate_on_test
from titanic.preprocessing import build_preprocessor, engineer_features, encoded_feature_names
from titanic.training import cross_validate_baselines, select_best_model, tune_all_models


def run_preprocessing(raw: pd.DataFrame):
    """Notebook 01 logic: engineer features, split, fit and apply the preprocessor."""
    data = engineer_features(raw)

    X_all = data[config.FEATURE_COLUMNS].copy()
    y_all = data[config.TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=config.TEST_SIZE,
        stratify=y_all, random_state=config.RANDOM_STATE,
    )

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    names = encoded_feature_names(preprocessor)
    X_train_p = pd.DataFrame(preprocessor.transform(X_train), columns=names, index=X_train.index)
    X_test_p = pd.DataFrame(preprocessor.transform(X_test), columns=names, index=X_test.index)
    return preprocessor, X_train_p, X_test_p, y_train, y_test


def main():
    parser = argparse.ArgumentParser(description="Titanic end-to-end pipeline runner")
    parser.add_argument("--data", required=True, help="Path to Titanic-Dataset.csv")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="Skip hyperparameter search (baselines only)")
    args = parser.parse_args()

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- 01: preprocessing
    print("[1/3] Preprocessing")
    raw = pd.read_csv(args.data)
    preprocessor, X_train, X_test, y_train, y_test = run_preprocessing(raw)
    print(f"  train {X_train.shape}, test {X_test.shape}, "
          f"features: {list(X_train.columns)}")

    joblib.dump(preprocessor, config.ARTIFACTS_DIR / config.PREPROCESSOR_FILE)
    X_train.to_csv(config.ARTIFACTS_DIR / config.X_TRAIN_FILE, index=False)
    X_test.to_csv(config.ARTIFACTS_DIR / config.X_TEST_FILE, index=False)
    y_train.to_frame(config.TARGET).to_csv(config.ARTIFACTS_DIR / config.Y_TRAIN_FILE, index=False)
    y_test.to_frame(config.TARGET).to_csv(config.ARTIFACTS_DIR / config.Y_TEST_FILE, index=False)

    # ------------------------------------------------------------- 02: training
    print("[2/3] Training")
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    print("  Baseline cross-validation")
    print(cross_validate_baselines(X_train, y_train, cv)[["accuracy", "roc_auc"]]
          .round(4).to_string())

    if args.skip_tuning:
        raise SystemExit("--skip-tuning stops after baselines; artifacts of notebook 02 "
                         "are not overwritten in that mode.")

    print("  Hyperparameter tuning (this can take several minutes)")
    t0 = time.perf_counter()
    results, estimators, params = tune_all_models(X_train, y_train, cv)
    print(f"  Tuning finished in {time.perf_counter() - t0:.1f}s")
    print(results[["accuracy", "precision", "recall", "f1", "roc_auc"]]
          .round(4).sort_values("accuracy", ascending=False).to_string())

    best_name = select_best_model(results)
    best_model = estimators[best_name]
    print(f"  Selected model: {best_name}")

    joblib.dump(best_model, config.ARTIFACTS_DIR / config.MODEL_FILE)
    metadata = {
        "model_name": best_name,
        "best_params": params[best_name],
        "cv_metrics_mean": {m: float(results.loc[best_name, m]) for m in config.SCORING_METRICS},
        "cv_accuracy_std": float(results.loc[best_name, "std_accuracy"]),
        "cv_strategy": f"StratifiedKFold(n_splits={config.CV_FOLDS}, "
                       f"shuffle=True, random_state={config.RANDOM_STATE})",
        "all_model_cv_results": results.to_dict(),
        "feature_names": list(X_train.columns),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "random_state": config.RANDOM_STATE,
        "trained_on": "X_train.csv / y_train.csv from 01_data_processing.ipynb",
        "library_versions": {},
    }
    joblib.dump(metadata, config.ARTIFACTS_DIR / config.METADATA_FILE)

    # ------------------------------------------------------------- 03: evaluation
    print("[3/3] Independent test-set evaluation")
    evaluation = evaluate_on_test(best_model, X_test, y_test)
    for name, value in evaluation["metrics"].items():
        print(f"  {name:<10} {value:.4f}")
    print(evaluation["report"])

    with open(config.ARTIFACTS_DIR / config.MANIFEST_FILE, "w", encoding="utf-8") as handle:
        json.dump({
            "best_model": best_name,
            "test_metrics": evaluation["metrics"],
            "n_test": evaluation["n_samples"],
        }, handle, indent=2)
    print(f"All artifacts saved to: {config.ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
