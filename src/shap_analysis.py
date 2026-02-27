"""
SHAP analysis for the Olist late delivery risk model.

Generates:
  1. Global beeswarm plot (top 10 features) → experiments/shap_plots/shap_beeswarm.png
  2. Three local waterfall plots:
     a. True positive (high-risk order correctly predicted late)
     b. False positive (on-time order wrongly flagged)
     c. False negative (late order missed by model)
  3. Plain-English explanations printed for each case.

Usage:
    python src/shap_analysis.py
    python src/shap_analysis.py --data-dir Dataset --model-path models/lgbm_model.pkl

Author: Rishi
"""

import argparse
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")

OUT_DIR = Path("experiments/shap_plots")


def load_model(model_path):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def plain_english_explanation(shap_values_row, feature_names, base_value, prediction, is_late):
    """Generate a plain-English explanation sentence from SHAP values."""
    # Get top 3 contributing features (by absolute SHAP value)
    abs_shap = np.abs(shap_values_row)
    top_idx = np.argsort(abs_shap)[::-1][:3]

    parts = []
    for i in top_idx:
        fname = feature_names[i]
        sv = shap_values_row[i]
        direction = "increased" if sv > 0 else "decreased"
        # Make feature names more readable
        readable = fname.replace("_", " ").replace("seller reg ", "seller region=").replace("cust reg ", "customer region=")
        parts.append(f"{readable} {direction} late-risk by {abs(sv):.3f}")

    outcome = "late" if is_late else "on-time"
    pred_label = "flagged as high-risk" if prediction == 1 else "not flagged"
    confidence = "correctly" if (prediction == 1 and is_late) or (prediction == 0 and not is_late) else "incorrectly"

    explanation = (
        f"This order was {confidence} {pred_label} (actual: {outcome}). "
        f"The top drivers were: {parts[0]}; {parts[1]}; and {parts[2]}. "
        f"The baseline late probability is {base_value:.3f}."
    )
    return explanation


def run_shap_analysis(data_dir="Dataset", model_path="models/lgbm_model.pkl"):
    print("=" * 70)
    print("SHAP ANALYSIS")
    print("=" * 70)

    # Load model
    bundle = load_model(model_path)
    model = bundle["model"]
    threshold = bundle["threshold"]
    model_name = bundle["model_name"]
    print(f"Model: {model_name}  |  Threshold: {threshold:.4f}")

    # Load test data
    from feature_pipeline import build_feature_matrix, get_stable_columns
    result = build_feature_matrix(data_dir)
    stable_cols = get_stable_columns(result["feature_names"])
    X_test = result["X_test"][stable_cols].reset_index(drop=True)
    y_test = result["y_test"].reset_index(drop=True)
    feature_names = list(X_test.columns)

    # Predictions
    test_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (test_prob >= threshold).astype(int)

    print(f"Test set: {len(X_test):,} orders")
    print(f"Computing SHAP values (TreeExplainer)...")

    # -------------------------------------------------------------------
    # SHAP values via TreeExplainer (fast for tree-based models)
    # -------------------------------------------------------------------
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # For binary classification, shap_values may be a list [class0, class1]
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]  # SHAP for the positive class (late)
    else:
        shap_vals = shap_values

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[1]  # positive class

    print(f"SHAP values computed. Shape: {shap_vals.shape}")
    print(f"Base value (expected log-odds of late): {base_value:.4f}")

    # Create output directory
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------
    # 1. Global beeswarm plot (top 10 features)
    # -------------------------------------------------------------------
    print("\n--- Global Beeswarm Plot (Top 10 Features) ---")

    shap_explanation = shap.Explanation(
        values=shap_vals,
        base_values=np.full(len(shap_vals), base_value),
        data=X_test.values,
        feature_names=feature_names,
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    shap.plots.beeswarm(shap_explanation, max_display=10, show=False)
    plt.title("SHAP Beeswarm — Top 10 Features (LightGBM, Test Set)", fontsize=14)
    plt.tight_layout()
    beeswarm_path = OUT_DIR / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {beeswarm_path}")

    # Print top features by mean |SHAP|
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:10]
    print("\n  Feature importance (mean |SHAP value|):")
    for i in top_idx:
        print(f"    {feature_names[i]:<35s}  {mean_abs[i]:.4f}")

    # -------------------------------------------------------------------
    # 2. Select exemplar orders for waterfall plots
    # -------------------------------------------------------------------
    # True positive: correctly predicted late, highest confidence
    tp_mask = (y_pred == 1) & (y_test == 1)
    tp_indices = np.where(tp_mask)[0]

    # False positive: predicted late but actually on-time, highest confidence
    fp_mask = (y_pred == 1) & (y_test == 0)
    fp_indices = np.where(fp_mask)[0]

    # False negative: missed late order, lowest predicted probability among actual lates
    fn_mask = (y_pred == 0) & (y_test == 1)
    fn_indices = np.where(fn_mask)[0]

    # Pick exemplars by prediction confidence
    exemplars = {}
    if len(tp_indices) > 0:
        best_tp = tp_indices[np.argmax(test_prob[tp_indices])]
        exemplars["true_positive"] = best_tp
    if len(fp_indices) > 0:
        best_fp = fp_indices[np.argmax(test_prob[fp_indices])]
        exemplars["false_positive"] = best_fp
    if len(fn_indices) > 0:
        best_fn = fn_indices[np.argmin(test_prob[fn_indices])]
        exemplars["false_negative"] = best_fn

    # -------------------------------------------------------------------
    # 3. Waterfall plots + explanations
    # -------------------------------------------------------------------
    for label, idx in exemplars.items():
        print(f"\n--- Waterfall: {label.replace('_', ' ').title()} (index={idx}) ---")
        print(f"  Predicted prob: {test_prob[idx]:.4f}  |  Threshold: {threshold:.4f}")
        print(f"  Actual: {'LATE' if y_test.iloc[idx] == 1 else 'ON-TIME'}  |  "
              f"Predicted: {'LATE' if y_pred[idx] == 1 else 'ON-TIME'}")

        # Print key feature values for this order
        print(f"  Key features:")
        sv = shap_vals[idx]
        top3 = np.argsort(np.abs(sv))[::-1][:5]
        for i in top3:
            print(f"    {feature_names[i]:<35s} = {X_test.iloc[idx, i]:.4f}  "
                  f"(SHAP: {sv[i]:+.4f})")

        # Plain English explanation
        is_late = y_test.iloc[idx] == 1
        prediction = y_pred[idx]
        explanation = plain_english_explanation(sv, feature_names, base_value, prediction, is_late)
        print(f"  Explanation: {explanation}")

        # Waterfall plot
        single_explanation = shap.Explanation(
            values=sv,
            base_values=base_value,
            data=X_test.iloc[idx].values,
            feature_names=feature_names,
        )

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.plots.waterfall(single_explanation, max_display=10, show=False)
        title = label.replace("_", " ").title()
        actual = "Late" if is_late else "On-Time"
        pred = "Flagged" if prediction == 1 else "Not Flagged"
        plt.title(f"SHAP Waterfall — {title}\n"
                  f"(Actual: {actual}, Predicted: {pred}, P(late)={test_prob[idx]:.3f})",
                  fontsize=12)
        plt.tight_layout()
        plot_path = OUT_DIR / f"shap_waterfall_{label}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {plot_path}")

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SHAP ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"  Plots saved to: {OUT_DIR}/")
    print(f"  Files:")
    for f in sorted(OUT_DIR.glob("*.png")):
        print(f"    {f.name}")

    return {
        "shap_values": shap_vals,
        "base_value": base_value,
        "feature_names": feature_names,
        "exemplars": exemplars,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SHAP analysis for late delivery model")
    parser.add_argument("--data-dir", default="Dataset")
    parser.add_argument("--model-path", default="models/lgbm_model.pkl")
    args = parser.parse_args()

    run_shap_analysis(data_dir=args.data_dir, model_path=args.model_path)
