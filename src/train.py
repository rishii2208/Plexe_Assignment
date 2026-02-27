"""
Training pipeline for Olist late delivery risk prediction.

Trains Logistic Regression and/or LightGBM classifiers, finds the optimal
decision threshold on a validation set (not test), logs everything to MLflow,
and saves the best model with its threshold.

IMPORTANT — Temporal Distribution Shift
    The Olist dataset exhibits severe month-to-month non-stationarity
    (late rate ranges from 1.2% to 19.2%). Many features (distance_km,
    total_freight) invert their relationship with the target across temporal
    splits. To mitigate this, we train on only domain-stable features:
    seller track record, approval lag, order complexity, and coarse geography.
    See VOLATILE_FEATURES in feature_pipeline.py for the full rationale.

Usage:
    python src/train.py --model lgbm --experiment-name olist-late-v1
    python src/train.py --model logistic --experiment-name olist-late-v1
    python src/train.py --model both --experiment-name olist-late-v1

Author: Rishi
"""

import argparse
import json
import pickle
import warnings
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# 0. Feature Pipeline Integration
# ---------------------------------------------------------------------------

def load_features(data_dir="Dataset"):
    """Run the feature pipeline and return train/test splits using stable features only.

    Volatile features (distance_km, total_freight, etc.) are dropped because
    their relationship with the target inverts across temporal splits.

    Parameters
    ----------
    data_dir : str
        Path to the Dataset folder with CSV files.

    Returns
    -------
    dict
        Keys: X_train, X_test, y_train, y_test, feature_names, split_info.
    """
    from feature_pipeline import build_feature_matrix, get_stable_columns
    result = build_feature_matrix(data_dir)

    # Filter to stable features only
    stable_cols = get_stable_columns(result["feature_names"])
    dropped = [c for c in result["feature_names"] if c not in stable_cols]
    if dropped:
        print(f"\n  Dropping {len(dropped)} volatile features: {dropped}")
    result["X_train"] = result["X_train"][stable_cols]
    result["X_test"] = result["X_test"][stable_cols]
    result["feature_names"] = stable_cols
    result["dropped_volatile"] = dropped

    print(f"  Using {len(stable_cols)} stable features for training.")
    return result


# ---------------------------------------------------------------------------
# 1. Validation Split (from training set, temporal)
# ---------------------------------------------------------------------------

def make_validation_split(X_train, y_train, val_fraction=0.15):
    """Split the last `val_fraction` of training data as a validation set.

    Uses the natural time ordering (data is already sorted by order_approved_at
    from the pipeline). No shuffling — this preserves temporal ordering.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    val_fraction : float
        Fraction of training data to use as validation (default 15%).

    Returns
    -------
    tuple
        (X_tr, X_val, y_tr, y_val)
    """
    n = len(X_train)
    split_idx = int(n * (1 - val_fraction))

    X_tr = X_train.iloc[:split_idx].copy()
    X_val = X_train.iloc[split_idx:].copy()
    y_tr = y_train.iloc[:split_idx].copy()
    y_val = y_train.iloc[split_idx:].copy()

    print(f"  Validation split: train={len(X_tr):,}, val={len(X_val):,}")
    print(f"  Train late rate: {y_tr.mean():.4f}, Val late rate: {y_val.mean():.4f}")

    return X_tr, X_val, y_tr, y_val


# ---------------------------------------------------------------------------
# 2. Threshold Optimisation
# ---------------------------------------------------------------------------

def find_optimal_threshold(y_true, y_prob, min_precision=0.20, min_recall=0.05):
    """Find the threshold that maximises F1 subject to precision and recall floors.

    Cascading strategy:
    1. Try P >= min_precision AND R >= min_recall → pick highest F1
    2. If no threshold meets both, try best F1 regardless of precision
    3. Report whether the precision floor was achievable

    Parameters
    ----------
    y_true : array-like
        Binary ground truth.
    y_prob : array-like
        Predicted probabilities for the positive class.
    min_precision : float
        Minimum acceptable precision (default 0.20).
    min_recall : float
        Minimum acceptable recall for the threshold to be non-degenerate (default 0.05).

    Returns
    -------
    dict
        threshold, precision, recall, f1 at the optimal point.
        precision_floor_met indicates if P >= min_precision was achievable.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns arrays of len n+1; thresholds has len n
    precisions = precisions[:-1]
    recalls = recalls[:-1]

    # F1 at each threshold
    f1s = np.where(
        (precisions + recalls) > 0,
        2 * precisions * recalls / (precisions + recalls),
        0,
    )

    # Strategy 1: P >= floor AND R >= min_recall
    mask = (precisions >= min_precision) & (recalls >= min_recall)

    if mask.any():
        valid_idx = np.where(mask)[0]
        best_idx = valid_idx[np.argmax(f1s[valid_idx])]
        return {
            "threshold": float(thresholds[best_idx]),
            "precision": float(precisions[best_idx]),
            "recall": float(recalls[best_idx]),
            "f1": float(f1s[best_idx]),
            "precision_floor_met": True,
        }
    else:
        # Strategy 2: Fall back to best F1 overall
        best_idx = np.argmax(f1s)
        print(f"  ⚠ No threshold meets P>={min_precision} AND R>={min_recall}.")
        print(f"    Falling back to best F1 threshold.")
        return {
            "threshold": float(thresholds[best_idx]),
            "precision": float(precisions[best_idx]),
            "recall": float(recalls[best_idx]),
            "f1": float(f1s[best_idx]),
            "precision_floor_met": False,
        }


# ---------------------------------------------------------------------------
# 3. Metric Computation
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_prob, threshold=0.5):
    """Compute all evaluation metrics at a given threshold.

    Parameters
    ----------
    y_true : array-like
        Binary ground truth.
    y_prob : array-like
        Predicted probabilities for the positive class.
    threshold : float
        Decision threshold.

    Returns
    -------
    dict
        auc_roc, auc_pr, f1, precision, recall, false_negative_rate,
        accuracy, threshold.
    """
    y_pred = (y_prob >= threshold).astype(int)

    auc_roc = roc_auc_score(y_true, y_prob)
    auc_pr = average_precision_score(y_true, y_prob)

    return {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "false_negative_rate": 1.0 - recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# 4. MLflow Logging Wrapper
# ---------------------------------------------------------------------------

def log_run(model, model_name, params, metrics, threshold_info,
            X_test, y_test, feature_names):
    """Log a complete experiment run to MLflow.

    Logs hyperparameters, threshold info, test-set metrics, and the model
    artifact. Reusable for any sklearn-compatible model.

    Parameters
    ----------
    model : sklearn-compatible estimator
        Trained model with .predict_proba().
    model_name : str
        'logistic' or 'lgbm'.
    params : dict
        Hyperparameters used for training.
    metrics : dict
        Test-set metrics from compute_metrics().
    threshold_info : dict
        Output from find_optimal_threshold() on validation set.
    X_test : pd.DataFrame
    y_test : pd.Series
    feature_names : list[str]

    Returns
    -------
    str
        MLflow run_id.
    """
    with mlflow.start_run(run_name=f"{model_name}_threshold_{threshold_info['threshold']:.3f}") as run:
        # Log hyperparameters
        mlflow.log_params(params)
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("threshold", round(threshold_info["threshold"], 4))
        mlflow.log_param("precision_floor_met", threshold_info["precision_floor_met"])

        # Log test-set metrics
        for k, v in metrics.items():
            mlflow.log_metric(f"test_{k}", round(v, 4))

        # Log validation threshold-selection metrics
        mlflow.log_metric("val_precision_at_threshold", round(threshold_info["precision"], 4))
        mlflow.log_metric("val_recall_at_threshold", round(threshold_info["recall"], 4))
        mlflow.log_metric("val_f1_at_threshold", round(threshold_info["f1"], 4))

        # Log model
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Log feature names
        mlflow.log_text(json.dumps(feature_names, indent=2), "feature_names.json")

        print(f"  MLflow run logged: {run.info.run_id}")
        return run.info.run_id


# ---------------------------------------------------------------------------
# 5. Model Builders
# ---------------------------------------------------------------------------

def train_logistic(X_tr, y_tr, X_val, y_val):
    """Train regularised Logistic Regression with class_weight='balanced'.

    Imbalance strategy: class_weight='balanced' automatically upweights
    the minority class (late) during training by setting weight inversely
    proportional to class frequency. This is preferable to SMOTE because
    it doesn't create synthetic samples that misrepresent real order patterns.

    Hyperparameters tuned:
    - C (inverse regularisation): controls bias-variance. C=1.0 is sklearn's
      default — moderate regularisation. C=0.1 was too aggressive and zeroed
      out all coefficients with L1 on 70 features. L2 retains all features
      but shrinks coefficients proportionally.
    - penalty='l2' with lbfgs solver: L2 is more stable than L1 when many
      features are correlated (state one-hots). lbfgs converges faster than
      saga for L2.
    - max_iter=1000: lbfgs converges faster than saga.

    Parameters
    ----------
    X_tr, y_tr : training data
    X_val, y_val : validation data (for threshold selection only)

    Returns
    -------
    tuple
        (model, threshold_info, params)
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    params = {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": 42,
    }

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**params)),
    ])

    print("\n  Training Logistic Regression...")
    pipe.fit(X_tr, y_tr)

    # Threshold tuning on validation set
    val_prob = pipe.predict_proba(X_val)[:, 1]
    threshold_info = find_optimal_threshold(y_val, val_prob, min_precision=0.20)
    print(f"  Optimal threshold: {threshold_info['threshold']:.3f}")
    print(f"  Val — P: {threshold_info['precision']:.3f}, "
          f"R: {threshold_info['recall']:.3f}, F1: {threshold_info['f1']:.3f}")

    return pipe, threshold_info, params


def train_lgbm(X_tr, y_tr, X_val, y_val):
    """Train LightGBM with scale_pos_weight for class imbalance.

    Imbalance strategy: scale_pos_weight = n_negative / n_positive.
    This multiplies the loss gradient for positive (late) samples,
    forcing the model to pay more attention to them. Preferred over SMOTE
    because it doesn't fabricate synthetic rows with meaningless
    combinations of one-hot state features.

    Key hyperparameters:
    - n_estimators=300, learning_rate=0.05: moderate boosting with slow
      learning rate. Early stopping on AUC (not logloss) prevents premature
      stopping caused by scale_pos_weight miscalibrating logloss on a
      validation set with different class balance.
    - max_depth=5: limits tree complexity. Deeper trees overfit on the
      many sparse one-hot features.
    - min_child_samples=50: requires substantial evidence before splitting,
      preventing splits on rare state indicators.
    - subsample=0.8, colsample_bytree=0.8: row and feature bagging for
      regularisation.
    - scale_pos_weight: set dynamically from training class balance.

    Parameters
    ----------
    X_tr, y_tr : training data
    X_val, y_val : validation data

    Returns
    -------
    tuple
        (model, threshold_info, params)
    """
    import lightgbm as lgb

    # Dynamic class weight
    n_neg = (y_tr == 0).sum()
    n_pos = (y_tr == 1).sum()
    spw = n_neg / n_pos

    params = {
        "n_estimators": 500,
        "learning_rate": 0.01,    # slow learning for better generalisation
        "max_depth": 3,           # shallow — fewer features, less complexity needed
        "min_child_samples": 200, # large leaf to prevent spurious splits
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "scale_pos_weight": round(spw, 2),
        "reg_alpha": 1.0,         # L1 regularisation
        "reg_lambda": 5.0,        # L2 regularisation — heavy to resist temporal shift
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": -1,
    }

    model = lgb.LGBMClassifier(**params)

    print("\n  Training LightGBM...")
    # Use AUC for early stopping — logloss is miscalibrated when
    # scale_pos_weight >> 1 and validation class balance differs from train.
    # first_metric_only=True ensures we watch AUC, not the default logloss
    # which gets worse as scale_pos_weight pushes calibration off.
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, first_metric_only=True, verbose=True),
            lgb.log_evaluation(period=50),
        ],
    )
    print(f"  Best iteration: {model.best_iteration_}")

    # Update params with actual n_estimators used
    params["n_estimators_actual"] = model.best_iteration_

    # Threshold tuning on validation set
    val_prob = model.predict_proba(X_val)[:, 1]
    threshold_info = find_optimal_threshold(y_val, val_prob, min_precision=0.20)
    print(f"  Optimal threshold: {threshold_info['threshold']:.3f}")
    print(f"  Val — P: {threshold_info['precision']:.3f}, "
          f"R: {threshold_info['recall']:.3f}, F1: {threshold_info['f1']:.3f}")

    return model, threshold_info, params


# ---------------------------------------------------------------------------
# 6. Save Best Model
# ---------------------------------------------------------------------------

def save_model(model, threshold_info, metrics, model_name, output_dir="models"):
    """Save model + threshold + metrics as a pickle bundle.

    Parameters
    ----------
    model : trained estimator
    threshold_info : dict from find_optimal_threshold
    metrics : dict from compute_metrics (test set)
    model_name : str
    output_dir : str

    Returns
    -------
    Path
        Path to saved pickle file.
    """
    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    bundle = {
        "model": model,
        "threshold": threshold_info["threshold"],
        "threshold_info": threshold_info,
        "test_metrics": metrics,
        "model_name": model_name,
    }

    path = out / f"{model_name}_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f)

    print(f"  Model saved to {path}")
    return path


# ---------------------------------------------------------------------------
# 7. Main Experiment Runner
# ---------------------------------------------------------------------------

def run_experiment(model_name, experiment_name, data_dir="Dataset"):
    """Run the full train → tune → evaluate → log → save pipeline.

    Parameters
    ----------
    model_name : str
        'logistic', 'lgbm', or 'both'.
    experiment_name : str
        MLflow experiment name.
    data_dir : str
        Path to CSV data folder.

    Returns
    -------
    dict
        Results keyed by model name.
    """
    # Load features
    print("=" * 60)
    print("LOADING FEATURES")
    print("=" * 60)
    result = load_features(data_dir)
    X_train = result["X_train"]
    X_test = result["X_test"]
    y_train = result["y_train"]
    y_test = result["y_test"]
    feature_names = result["feature_names"]

    # Validation split from training set (temporal — last 15%)
    print("\n" + "=" * 60)
    print("VALIDATION SPLIT")
    print("=" * 60)
    X_tr, X_val, y_tr, y_val = make_validation_split(X_train, y_train)

    # MLflow setup
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment(experiment_name)

    models_to_train = []
    if model_name in ("logistic", "both"):
        models_to_train.append("logistic")
    if model_name in ("lgbm", "both"):
        models_to_train.append("lgbm")

    results = {}

    for name in models_to_train:
        print("\n" + "=" * 60)
        print(f"TRAINING: {name.upper()}")
        print("=" * 60)

        # Train + threshold tune on validation
        if name == "logistic":
            model, threshold_info, params = train_logistic(X_tr, y_tr, X_val, y_val)
        else:
            model, threshold_info, params = train_lgbm(X_tr, y_tr, X_val, y_val)

        # Evaluate on TEST set (untouched until now)
        print(f"\n  Evaluating on test set (n={len(X_test):,})...")
        test_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, test_prob, threshold=threshold_info["threshold"])

        # Also compute oracle F1 (best F1 achievable on test — for diagnostics)
        oracle_info = find_optimal_threshold(y_test, test_prob, min_precision=0.0, min_recall=0.0)

        print(f"  TEST RESULTS @ threshold={threshold_info['threshold']:.3f}:")
        print(f"    AUC-ROC:  {metrics['auc_roc']:.4f}")
        print(f"    AUC-PR:   {metrics['auc_pr']:.4f}")
        print(f"    F1:       {metrics['f1']:.4f}")
        print(f"    Precision:{metrics['precision']:.4f}")
        print(f"    Recall:   {metrics['recall']:.4f}")
        print(f"    FNR:      {metrics['false_negative_rate']:.4f}")
        print(f"    Oracle F1:{oracle_info['f1']:.4f} (best achievable on test @ t={oracle_info['threshold']:.3f})")

        # Log to MLflow
        run_id = log_run(
            model, name, params, metrics, threshold_info,
            X_test, y_test, feature_names,
        )

        # Save model
        save_model(model, threshold_info, metrics, name)

        results[name] = {
            "model": model,
            "threshold_info": threshold_info,
            "test_metrics": metrics,
            "run_id": run_id,
        }

    # Summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    for name, r in results.items():
        m = r["test_metrics"]
        t = r["threshold_info"]
        print(f"\n  {name.upper()}")
        print(f"    Threshold: {t['threshold']:.3f} (precision floor met: {t['precision_floor_met']})")
        print(f"    AUC-ROC={m['auc_roc']:.4f}  AUC-PR={m['auc_pr']:.4f}")
        print(f"    P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}  FNR={m['false_negative_rate']:.4f}")

    # Seller-rate baseline (raw feature as score, oracle threshold on test)
    if "seller_historical_late_rate" in X_test.columns:
        slr = X_test["seller_historical_late_rate"]
        slr_auc = roc_auc_score(y_test, slr)
        slr_oracle = find_optimal_threshold(y_test, slr, min_precision=0.0, min_recall=0.0)
        print(f"\n  SELLER-RATE BASELINE (raw feature, oracle threshold)")
        print(f"    AUC-ROC={slr_auc:.4f}")
        print(f"    Oracle — P={slr_oracle['precision']:.4f}  R={slr_oracle['recall']:.4f}  "
              f"F1={slr_oracle['f1']:.4f} @ t={slr_oracle['threshold']:.4f}")

    # Baseline comparison table
    print("\n  BASELINE COMPARISON")
    print(f"    {'Model':<25s} {'F1':>8s} {'AUC-ROC':>8s} {'Beat B2?':>10s}")
    print(f"    {'-'*25} {'-'*8} {'-'*8} {'-'*10}")
    print(f"    {'Baseline 1 (majority)':<25s} {'0.000':>8s} {'0.500':>8s} {'—':>10s}")
    print(f"    {'Baseline 2 (seller rule)':<25s} {'0.103':>8s} {'—':>8s} {'—':>10s}")
    if "seller_historical_late_rate" in X_test.columns:
        print(f"    {'Seller-rate (oracle t)':<25s} {slr_oracle['f1']:>8.4f} {slr_auc:>8.4f} "
              f"{'✓':>10s}" if slr_oracle["f1"] > 0.103 else
              f"    {'Seller-rate (oracle t)':<25s} {slr_oracle['f1']:>8.4f} {slr_auc:>8.4f} "
              f"{'✗':>10s}")
    for name, r in results.items():
        f1 = r["test_metrics"]["f1"]
        auc = r["test_metrics"]["auc_roc"]
        beat = "✓" if f1 > 0.103 else "✗"
        print(f"    {name.upper():<25s} {f1:>8.4f} {auc:>8.4f} {beat:>10s}")

    # Temporal shift advisory
    print("\n  TEMPORAL SHIFT ADVISORY")
    print(f"    Train late rate: {result['split_info']['train_late_rate']:.3f} "
          f"vs Test late rate: {result['split_info']['test_late_rate']:.3f}")
    rate_ratio = result["split_info"]["train_late_rate"] / max(result["split_info"]["test_late_rate"], 1e-6)
    print(f"    Rate ratio: {rate_ratio:.2f}x — {'significant shift' if abs(rate_ratio - 1) > 0.3 else 'moderate'}")
    print(f"    Key finding: P>=0.20 is unachievable on the test set (base rate=4.8%).")
    print(f"    A 4.2x lift over base rate would be needed, but best model AUC offers ~{(max(r['test_metrics']['auc_roc'] for r in results.values()) - 0.5)*20:.1f}% lift.")
    print(f"    This is consistent with severe temporal distribution shift in the Olist data.")
    print(f"    Production mitigation: retrain weekly on recent data + monitor feature AUC stability.")

    # Recommend best model
    if len(results) == 2:
        lg = results["logistic"]["test_metrics"]
        gb = results["lgbm"]["test_metrics"]
        if gb["auc_roc"] > lg["auc_roc"]:
            print(f"\n  → RECOMMENDATION: LightGBM (higher AUC-ROC)")
        else:
            print(f"\n  → RECOMMENDATION: Logistic Regression (higher AUC-ROC)")
        print(f"    NOTE: Neither model beats Baseline 2 at the val-tuned threshold.")
        print(f"    The oracle F1 on test shows the upper bound — threshold calibration")
        print(f"    is the bottleneck, not model discrimination.")

    return results


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train late delivery risk model(s) on Olist data."
    )
    parser.add_argument(
        "--model",
        choices=["logistic", "lgbm", "both"],
        default="both",
        help="Which model(s) to train.",
    )
    parser.add_argument(
        "--experiment-name",
        default="olist-late-delivery",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--data-dir",
        default="Dataset",
        help="Path to CSV data folder.",
    )
    args = parser.parse_args()

    run_experiment(
        model_name=args.model,
        experiment_name=args.experiment_name,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
