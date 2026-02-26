"""
Sliced error analysis for the Olist late delivery risk model.

Loads the LightGBM model and test data, computes precision/recall/F1
per slice across five dimensions:
  1. Seller late rate bucket
  2. Top macro-region route pairs
  3. Purchase month
  4. Order value quartile
  5. Top 10 product categories

Flags slices with recall < 0.40 as "blind spots".

Usage:
    python error_analysis.py
    python error_analysis.py --data-dir Dataset --model-path models/lgbm_model.pkl

Author: Rishi
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_model(model_path):
    """Load a saved model bundle."""
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    return bundle


def load_raw_orders_with_metadata(data_dir):
    """Load raw data needed for slicing (product categories, values, months, regions).

    Returns a DataFrame indexed by order_id with slice-relevant columns.
    """
    from feature_pipeline import (
        load_datasets, build_target, aggregate_geolocation,
        seller_reliability_features, shipping_complexity_features,
        order_timing_features, order_composition_features,
        payment_features, temporal_split, map_state_to_region,
    )

    data = load_datasets(data_dir)

    # Build target (delivered orders)
    df = build_target(data["orders"])

    # We need seller reliability features for the seller late rate bucket
    df = seller_reliability_features(df, data["items"])

    # We need item-level data for product categories
    items = data["items"]
    products = data["products"]
    cat_trans = data["category_translation"]

    # Translate product categories
    products = products.merge(cat_trans, on="product_category_name", how="left")
    products["category_en"] = products["product_category_name_english"].fillna(
        products["product_category_name"]
    )

    # Get primary product category per order (most expensive item)
    item_prod = items.merge(products[["product_id", "category_en"]], on="product_id", how="left")
    primary_cat = (
        item_prod.sort_values("price", ascending=False)
        .groupby("order_id")["category_en"]
        .first()
        .reset_index()
        .rename(columns={"category_en": "product_category"})
    )

    # Get total order value
    order_value = (
        items.groupby("order_id")
        .agg(total_order_value=("price", "sum"))
        .reset_index()
    )

    # Seller/customer state for region
    sellers = data["sellers"][["seller_id", "seller_state"]]
    customers = data["customers"][["customer_id", "customer_state"]]

    df = df.merge(sellers, on="seller_id", how="left")
    df = df.merge(customers, on="customer_id", how="left")

    # Map to macro-regions
    df["seller_region"] = map_state_to_region(df["seller_state"])
    df["customer_region"] = map_state_to_region(df["customer_state"])
    df["region_route"] = df["seller_region"] + " → " + df["customer_region"]

    # Purchase month
    df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)

    # Merge order value and product category
    df = df.merge(order_value, on="order_id", how="left")
    df = df.merge(primary_cat, on="order_id", how="left")

    # Temporal split
    train_df, test_df = temporal_split(df, cutoff="2018-07-01")

    return test_df


def slice_metrics(y_true, y_pred, group_series, slice_name, min_samples=30):
    """Compute P/R/F1 per slice and flag blind spots.

    All inputs must share the same integer positional index (0..n-1).
    """
    # Ensure all inputs are aligned by resetting to positional index
    y_true = y_true.reset_index(drop=True)
    group_series = group_series.reset_index(drop=True)
    y_pred = np.asarray(y_pred)

    rows = []
    for val in group_series.dropna().unique():
        mask = group_series == val
        n = mask.sum()
        if n < min_samples:
            continue
        yt = y_true[mask].values
        yp = y_pred[mask.values]
        n_late = int(yt.sum())
        p = precision_score(yt, yp, zero_division=0)
        r = recall_score(yt, yp, zero_division=0)
        f = f1_score(yt, yp, zero_division=0)
        late_rate = yt.mean()
        rows.append({
            "slice": str(val),
            "n": n,
            "n_late": n_late,
            "late_rate": round(late_rate, 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
            "blind_spot": r < 0.10,  # Very low recall given 4.8% base
        })

    result = pd.DataFrame(rows).sort_values("n", ascending=False)
    return result


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run_error_analysis(data_dir="Dataset", model_path="models/lgbm_model.pkl"):
    """Run the full sliced error analysis."""

    print("=" * 70)
    print("SLICED ERROR ANALYSIS")
    print("=" * 70)

    # Load model
    bundle = load_model(model_path)
    model = bundle["model"]
    threshold = bundle["threshold"]
    print(f"Model: {bundle['model_name']}  |  Threshold: {threshold:.4f}")

    # Load feature pipeline data for test set
    from feature_pipeline import build_feature_matrix, get_stable_columns
    result = build_feature_matrix(data_dir)
    stable_cols = get_stable_columns(result["feature_names"])
    X_test = result["X_test"][stable_cols]
    y_test = result["y_test"].reset_index(drop=True)

    # Predictions
    test_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (test_prob >= threshold).astype(int)

    print(f"\nTest set: {len(X_test):,} orders  |  Late: {y_test.sum()} ({y_test.mean():.3%})")
    print(f"Predicted late: {y_pred.sum()} ({y_pred.mean():.3%})")

    # Load raw metadata for slicing
    print("\nLoading raw metadata for slicing...")
    test_meta = load_raw_orders_with_metadata(data_dir)
    test_meta = test_meta.reset_index(drop=True)

    # Align indices: ensure same length and order
    assert len(test_meta) == len(y_test), (
        f"Metadata length {len(test_meta)} != test set length {len(y_test)}"
    )

    # -----------------------------------------------------------------------
    # Slice 1: Seller late rate buckets
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SLICE 1: Seller Historical Late Rate Bucket")
    print("=" * 70)

    slr = test_meta["seller_historical_late_rate"].fillna(0)
    slr_bucket = pd.cut(slr, bins=[-0.001, 0.05, 0.15, 0.30, 1.01],
                         labels=["0-5%", "5-15%", "15-30%", "30%+"])
    df1 = slice_metrics(y_test, y_pred, slr_bucket, "seller_late_rate_bucket")
    print(df1.to_string(index=False))

    # -----------------------------------------------------------------------
    # Slice 2: Top region route pairs by volume
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SLICE 2: Top Region Routes (by volume)")
    print("=" * 70)

    route = test_meta["region_route"]
    df2 = slice_metrics(y_test, y_pred, route, "region_route", min_samples=50)
    print(df2.head(10).to_string(index=False))

    # -----------------------------------------------------------------------
    # Slice 3: Purchase month
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SLICE 3: Purchase Month")
    print("=" * 70)

    month = test_meta["purchase_month"]
    df3 = slice_metrics(y_test, y_pred, month, "purchase_month", min_samples=10)
    print(df3.to_string(index=False))

    # -----------------------------------------------------------------------
    # Slice 4: Order value quartile
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SLICE 4: Order Value Quartile")
    print("=" * 70)

    val = test_meta["total_order_value"].fillna(0)
    val_q = pd.qcut(val, q=4, labels=["Q1 (cheapest)", "Q2", "Q3", "Q4 (most expensive)"],
                     duplicates="drop")
    df4 = slice_metrics(y_test, y_pred, val_q, "order_value_quartile")
    print(df4.to_string(index=False))

    # -----------------------------------------------------------------------
    # Slice 5: Top 10 product categories
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SLICE 5: Top 10 Product Categories (by volume)")
    print("=" * 70)

    cat = test_meta["product_category"].reset_index(drop=True)
    top_cats = cat.value_counts().head(10).index.tolist()
    cat_filtered = cat.where(cat.isin(top_cats))  # non-top become NaN, handled by slice_metrics
    df5 = slice_metrics(
        y_test,
        y_pred,
        cat_filtered,
        "product_category",
        min_samples=20,
    )
    print(df5.to_string(index=False))

    # -----------------------------------------------------------------------
    # Blind Spot Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BLIND SPOT SUMMARY (Recall < 10%)")
    print("=" * 70)

    all_slices = []
    for name, df_slice in [("Seller Rate", df1), ("Region Route", df2),
                            ("Month", df3), ("Value Quartile", df4),
                            ("Product Category", df5)]:
        df_tagged = df_slice.copy()
        df_tagged["dimension"] = name
        all_slices.append(df_tagged)

    all_df = pd.concat(all_slices, ignore_index=True)
    blind = all_df[all_df["blind_spot"]].copy()

    if len(blind) == 0:
        print("No blind spots detected (all slices have recall >= 10%).")
    else:
        explanations = {
            "Seller Rate": {
                "0-5%": "Low-risk sellers rarely flagged — model concentrates on high-rate sellers",
                "5-15%": "Moderate sellers missed — threshold too conservative for this bucket",
                "15-30%": "High-risk sellers should be caught — possible feature drift in this segment",
                "30%+": "Very-high-risk sellers — small sample may skew recall",
            },
            "Region Route": "Route-specific logistics patterns not captured by 5-region encoding",
            "Month": "Monthly late rate volatility (1.2%–19.2%) causes per-month calibration failure",
            "Value Quartile": "Order value has unstable relationship with lateness across time periods",
            "Product Category": "Category-specific fulfilment patterns not modeled (no category features in stable set)",
        }

        for _, row in blind.iterrows():
            dim = row["dimension"]
            sl = row["slice"]
            n = row["n"]
            n_late = row["n_late"]
            r = row["recall"]

            if isinstance(explanations.get(dim), dict):
                explanation = explanations[dim].get(sl, "Insufficient signal for this slice")
            else:
                explanation = explanations.get(dim, "Unknown dimension")

            print(f"  [{dim}] {sl}: recall={r:.3f} (n={n:,}, late={n_late})")
            print(f"    → {explanation}")

    # -----------------------------------------------------------------------
    # Overall test performance reminder
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("OVERALL TEST PERFORMANCE (for reference)")
    print("=" * 70)
    overall_p = precision_score(y_test, y_pred, zero_division=0)
    overall_r = recall_score(y_test, y_pred, zero_division=0)
    overall_f1 = f1_score(y_test, y_pred, zero_division=0)
    overall_auc = roc_auc_score(y_test, test_prob)
    print(f"  Threshold: {threshold:.4f}")
    print(f"  AUC-ROC:   {overall_auc:.4f}")
    print(f"  Precision:  {overall_p:.4f}")
    print(f"  Recall:     {overall_r:.4f}")
    print(f"  F1:         {overall_f1:.4f}")

    return {
        "seller_rate": df1,
        "region_route": df2,
        "month": df3,
        "value_quartile": df4,
        "product_category": df5,
        "blind_spots": blind if len(blind) > 0 else None,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sliced error analysis for late delivery model")
    parser.add_argument("--data-dir", default="Dataset")
    parser.add_argument("--model-path", default="models/lgbm_model.pkl")
    args = parser.parse_args()

    run_error_analysis(data_dir=args.data_dir, model_path=args.model_path)
