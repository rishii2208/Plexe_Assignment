"""
Feature engineering pipeline for Olist late delivery risk prediction.

Constraints enforced throughout:
  1. Temporal leakage: seller history uses expanding-window + shift(1) on time-sorted orders
  2. Target: is_late = delivered_date.dt.normalize() > estimated_date.dt.normalize()
  3. Geo join: median lat/lng per zip prefix; row-count assertions after every merge

Author: Rishi
"""

import numpy as np
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Brazilian state → macro-region mapping (5 regions, stable across time)
# Using one-hot on 27 states creates 50+ sparse features that overfit
# to period-specific correlations and flip direction across train/test.
# 5 macro-regions capture the structural logistics differences
# (North/Northeast are remote; South/Southeast have dense infrastructure).
# ---------------------------------------------------------------------------

STATE_TO_REGION = {
    # Norte
    "AC": "N", "AP": "N", "AM": "N", "PA": "N", "RO": "N", "RR": "N", "TO": "N",
    # Nordeste
    "AL": "NE", "BA": "NE", "CE": "NE", "MA": "NE", "PB": "NE",
    "PE": "NE", "PI": "NE", "RN": "NE", "SE": "NE",
    # Centro-Oeste
    "DF": "CO", "GO": "CO", "MT": "CO", "MS": "CO",
    # Sudeste
    "ES": "SE", "MG": "SE", "RJ": "SE", "SP": "SE",
    # Sul
    "PR": "S", "RS": "S", "SC": "S",
}


def map_state_to_region(state_series):
    """Map Brazilian state codes to 5 macro-regions.

    Parameters
    ----------
    state_series : pd.Series
        Series of two-letter state codes (e.g., 'SP', 'RJ').

    Returns
    -------
    pd.Series
        Macro-region codes: N, NE, CO, SE, S. Unknown states → 'UNK'.
    """
    return state_series.str.upper().map(STATE_TO_REGION).fillna("UNK")


# ---------------------------------------------------------------------------
# Volatile / Stable feature classification
# ---------------------------------------------------------------------------
# Diagnostic analysis (see diagnostic2.py, diagnostic3.py) showed that
# logistics-sensitive features INVERT direction across temporal splits:
#   distance_km:   train AUC=0.60 → test AUC=0.38  (−0.22 shift)
#   total_freight:  train AUC=0.58 → test AUC=0.40  (−0.18 shift)
# This is consistent with rapid operational change at Olist
# (monthly late rate swings from 1.2% to 19.2%).
#
# "Stable" features keep their sign direction across time:
#   seller_historical_late_rate: train AUC=0.61 → test AUC=0.57  (−0.04)
#   approval_lag_minutes:         train AUC=0.54 → test AUC=0.52  (−0.02)
# ---------------------------------------------------------------------------

VOLATILE_FEATURES = [
    "distance_km",
    "total_freight",
    "freight_to_price_ratio",
    "avg_product_volume_cm3",
    "total_weight_g",
]

STABLE_FEATURES = [
    "seller_historical_late_rate",
    "seller_historical_order_count",
    "approval_lag_minutes",
    "n_items",
    "purchase_hour",
    "same_region",
]


def get_stable_columns(feature_names):
    """Return feature names with volatile / logistics-sensitive columns removed.

    Parameters
    ----------
    feature_names : list[str]
        Full list of feature column names.

    Returns
    -------
    list[str]
        Subset that excludes VOLATILE_FEATURES.
    """
    return [c for c in feature_names if c not in VOLATILE_FEATURES]


# ---------------------------------------------------------------------------
# 0. Utilities
# ---------------------------------------------------------------------------

def safe_merge(left, right, on, how="left", tag=""):
    """Merge two DataFrames and assert the left side's row count is preserved.

    Parameters
    ----------
    left : pd.DataFrame
    right : pd.DataFrame
    on : str or list[str]
        Join key(s).
    how : str
        Join type (default 'left').
    tag : str
        Label printed in the assertion error message for debugging.

    Returns
    -------
    pd.DataFrame
        Merged frame with the same number of rows as *left*.
    """
    n_before = len(left)
    merged = left.merge(right, on=on, how=how)
    assert len(merged) == n_before, (
        f"[{tag}] Row fan-out: {n_before} → {len(merged)}. "
        "Check for duplicates in the right table's join key."
    )
    return merged


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance between two (lat, lon) arrays.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : array-like
        Coordinates in decimal degrees.

    Returns
    -------
    pd.Series
        Great-circle distance in kilometres. NaN where any input is NaN.
    """
    R = 6371.0  # Earth radius in km
    lat1, lon1, lat2, lon2 = (np.radians(x) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_datasets(data_dir):
    """Load all nine Olist CSVs into a dict of DataFrames.

    Parameters
    ----------
    data_dir : str or Path
        Folder containing the CSV files.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys: orders, items, payments, customers, sellers, products,
              reviews, geolocation, category_translation.
    """
    d = Path(data_dir)
    return {
        "orders":     pd.read_csv(d / "olist_orders_dataset.csv"),
        "items":      pd.read_csv(d / "olist_order_items_dataset.csv"),
        "payments":   pd.read_csv(d / "olist_order_payments_dataset.csv"),
        "customers":  pd.read_csv(d / "olist_customers_dataset.csv"),
        "sellers":    pd.read_csv(d / "olist_sellers_dataset.csv"),
        "products":   pd.read_csv(d / "olist_products_dataset.csv"),
        "reviews":    pd.read_csv(d / "olist_order_reviews_dataset.csv",
                                  encoding="latin1", on_bad_lines="skip"),
        "geolocation": pd.read_csv(d / "olist_geolocation_dataset.csv"),
        "category_translation": pd.read_csv(d / "product_category_name_translation.csv"),
    }


# ---------------------------------------------------------------------------
# 2. Target Definition
# ---------------------------------------------------------------------------

def build_target(orders):
    """Compute the binary late-delivery target on delivered orders.

    Constraint: both timestamps are normalized to date-only before comparison
    to avoid the midnight-truncation artefact.

    Parameters
    ----------
    orders : pd.DataFrame
        Raw orders table.

    Returns
    -------
    pd.DataFrame
        Delivered orders only, with 'is_late' (int 0/1) and parsed timestamps.
    """
    df = orders.copy()
    for col in ["order_purchase_timestamp", "order_approved_at",
                "order_delivered_customer_date", "order_estimated_delivery_date",
                "order_delivered_carrier_date"]:
        df[col] = pd.to_datetime(df[col])

    df = df[df["order_status"] == "delivered"].copy()
    df = df.dropna(subset=["order_delivered_customer_date",
                           "order_estimated_delivery_date"])

    # Normalize to date-only → avoids midnight-truncation inflation
    df["is_late"] = (
        df["order_delivered_customer_date"].dt.normalize()
        > df["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)

    return df


# ---------------------------------------------------------------------------
# 3. Geolocation Pre-processing
# ---------------------------------------------------------------------------

def aggregate_geolocation(geo):
    """Collapse geolocation to one row per zip_code_prefix (median lat/lng).

    Parameters
    ----------
    geo : pd.DataFrame
        Raw geolocation table (~1M rows).

    Returns
    -------
    pd.DataFrame
        Columns: geolocation_zip_code_prefix, lat, lng.
        One row per zip prefix.
    """
    return (
        geo.groupby("geolocation_zip_code_prefix")
        .agg(lat=("geolocation_lat", "median"),
             lng=("geolocation_lng", "median"))
        .reset_index()
    )


# ---------------------------------------------------------------------------
# 4. Feature Groups
# ---------------------------------------------------------------------------

def seller_reliability_features(df, items):
    """Seller historical late rate (expanding window + shift), order count, state.

    Temporal leakage constraint: for each order, the seller late rate is
    computed using ONLY orders approved strictly before the current one.

    Parameters
    ----------
    df : pd.DataFrame
        Delivered orders with 'is_late' and 'order_approved_at'.
    items : pd.DataFrame
        Order-items table (links orders → sellers).

    Returns
    -------
    pd.DataFrame
        Original *df* with added columns:
        - seller_historical_late_rate  (expanding window, shift-1)
        - seller_historical_order_count
        - seller_state
    """
    # One seller per order — take the first item's seller for multi-seller orders
    order_seller = (
        items.sort_values("order_item_id")
        .groupby("order_id")["seller_id"]
        .first()
        .reset_index()
    )
    df = safe_merge(df, order_seller, on="order_id", tag="order→seller")

    # Sort by approval time globally, then compute expanding stats per seller
    df = df.sort_values("order_approved_at").reset_index(drop=True)

    df["seller_historical_late_rate"] = (
        df.groupby("seller_id")["is_late"]
        .transform(lambda s: s.expanding().mean().shift(1))
    )
    df["seller_historical_order_count"] = (
        df.groupby("seller_id")["is_late"]
        .transform(lambda s: s.expanding().count().shift(1))
    )

    return df


def shipping_complexity_features(df, items, products, geo_unique, sellers, customers):
    """Geo distance, product weight/volume, freight-to-price ratio.

    Parameters
    ----------
    df : pd.DataFrame
        Working order-level DataFrame (must already have seller_id).
    items : pd.DataFrame
    products : pd.DataFrame
    geo_unique : pd.DataFrame
        Pre-aggregated geolocation (one row per zip).
    sellers : pd.DataFrame
    customers : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        *df* augmented with shipping features.
    """
    # --- Product aggregates per order ---
    item_prod = items.merge(products, on="product_id", how="left")
    order_product_agg = (
        item_prod.groupby("order_id")
        .agg(
            total_weight_g=("product_weight_g", "sum"),
            max_length_cm=("product_length_cm", "max"),
            max_height_cm=("product_height_cm", "max"),
            max_width_cm=("product_width_cm", "max"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
        )
        .reset_index()
    )
    df = safe_merge(df, order_product_agg, on="order_id", tag="order→product_agg")

    # Volumetric weight: (L × W × H) / 5000  (industry standard DIM factor)
    df["volumetric_weight"] = (
        df["max_length_cm"] * df["max_width_cm"] * df["max_height_cm"] / 5000
    )
    # Freight-to-price ratio: how much of the order cost is shipping
    df["freight_to_price_ratio"] = (
        df["total_freight"] / df["total_price"].replace(0, np.nan)
    )

    # --- Geo distance ---
    # Seller zip
    seller_zip = sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]].copy()
    df = safe_merge(df, seller_zip, on="seller_id", tag="order→seller_zip")

    # Customer zip
    customer_zip = customers[["customer_id", "customer_zip_code_prefix",
                               "customer_state"]].copy()
    df = safe_merge(df, customer_zip, on="customer_id", tag="order→customer_zip")

    # Merge geo for seller
    seller_geo = geo_unique.rename(columns={
        "geolocation_zip_code_prefix": "seller_zip_code_prefix",
        "lat": "seller_lat", "lng": "seller_lng"
    })
    df = safe_merge(df, seller_geo, on="seller_zip_code_prefix", tag="seller→geo")

    # Merge geo for customer
    customer_geo = geo_unique.rename(columns={
        "geolocation_zip_code_prefix": "customer_zip_code_prefix",
        "lat": "customer_lat", "lng": "customer_lng"
    })
    df = safe_merge(df, customer_geo, on="customer_zip_code_prefix", tag="customer→geo")

    # Haversine
    df["distance_km"] = haversine_km(
        df["seller_lat"], df["seller_lng"],
        df["customer_lat"], df["customer_lng"]
    )

    return df


def order_timing_features(df):
    """Temporal features derived from purchase & approval timestamps.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'order_purchase_timestamp' and 'order_approved_at'.

    Returns
    -------
    pd.DataFrame
        *df* with added columns: purchase_dow, purchase_month, purchase_hour,
        approval_lag_minutes.
    """
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek       # 0=Mon
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    df["approval_lag_minutes"] = (
        (df["order_approved_at"] - df["order_purchase_timestamp"])
        .dt.total_seconds() / 60.0
    )
    return df


def order_composition_features(df, items):
    """Multi-item / multi-seller order features.

    Parameters
    ----------
    df : pd.DataFrame
    items : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        *df* with: n_items, n_sellers.
    """
    comp = (
        items.groupby("order_id")
        .agg(n_items=("order_item_id", "count"),
             n_sellers=("seller_id", "nunique"))
        .reset_index()
    )
    df = safe_merge(df, comp, on="order_id", tag="order→composition")
    return df


def payment_features(df, payments):
    """Payment installments and payment type (credit_card as binary flag).

    Parameters
    ----------
    df : pd.DataFrame
    payments : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        *df* with: payment_installments, payment_value, is_credit_card,
        is_boleto.
    """
    # Aggregate to order level — some orders have multiple payment rows
    pay_agg = (
        payments.groupby("order_id")
        .agg(
            payment_installments=("payment_installments", "max"),
            payment_value=("payment_value", "sum"),
        )
        .reset_index()
    )

    # Payment type: take the primary (first sequential) payment method
    primary_type = (
        payments.sort_values("payment_sequential")
        .groupby("order_id")["payment_type"]
        .first()
        .reset_index()
    )
    pay_agg = pay_agg.merge(primary_type, on="order_id", how="left")
    pay_agg["is_credit_card"] = (pay_agg["payment_type"] == "credit_card").astype(int)
    pay_agg["is_boleto"] = (pay_agg["payment_type"] == "boleto").astype(int)
    pay_agg = pay_agg.drop(columns=["payment_type"])

    df = safe_merge(df, pay_agg, on="order_id", tag="order→payment")
    return df


# ---------------------------------------------------------------------------
# 5. Column Cleanup — Drop Leakage & Identifiers
# ---------------------------------------------------------------------------

LEAKAGE_COLUMNS = {
    # Post-prediction-point timestamps
    "order_delivered_carrier_date":   "Happens AFTER prediction point (order_approved_at)",
    "order_delivered_customer_date":  "This IS the target — raw delivery date",
    "order_estimated_delivery_date":  "Used in target definition only; as feature it leaks Olist's own estimate",
    # Identifiers (no predictive value, would cause overfitting)
    "order_id":        "Identifier, no signal",
    "customer_id":     "Identifier, no signal",
    "seller_id":       "Captured via seller_historical_late_rate; raw ID would overfit",
    "order_status":    "Always 'delivered' after filtering — constant column",
    # Raw timestamps (signal extracted into engineered features)
    "order_purchase_timestamp": "Extracted into dow/month/hour features",
    "order_approved_at":        "Extracted into timing features; raw stamp is train/test split key only",
    # Geo raw coords (used to compute distance_km, not needed raw)
    "seller_lat":  "Intermediate — used to compute distance_km",
    "seller_lng":  "Intermediate — used to compute distance_km",
    "customer_lat": "Intermediate — used to compute distance_km",
    "customer_lng": "Intermediate — used to compute distance_km",
    # Zip prefixes (captured via geo distance and state features)
    "seller_zip_code_prefix":   "Signal captured in distance_km and seller_state",
    "customer_zip_code_prefix": "Signal captured in distance_km and customer_state",
    # NOTE: seller_state and customer_state are NOT listed here because
    # build_feature_matrix() keeps them temporarily for region mapping,
    # then drops them after creating region one-hots + same_region.
}


def drop_leakage_and_ids(df):
    """Remove leakage columns and identifiers; return feature matrix + target.

    Parameters
    ----------
    df : pd.DataFrame
        Full engineered DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X, y) where X has only model-safe features and y is 'is_late'.
    """
    to_drop = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    y = df["is_late"].copy()
    X = df.drop(columns=to_drop + ["is_late"])
    return X, y


# ---------------------------------------------------------------------------
# 6. Null Handling
# ---------------------------------------------------------------------------

def handle_nulls(X):
    """Impute nulls with strategy-per-feature-group.

    Strategy:
    - seller_historical_late_rate/count: NaN means first order from this seller.
      Impute rate with global mean (conservative prior), count with 0.
    - distance_km: NaN means zip code not in geolocation table.
      Impute with median distance (these are rare; median is safest).
    - volumetric_weight / total_weight_g: NaN from missing product dimensions.
      Impute with median (dimension data is missing for ~1-2% of products).
    - freight_to_price_ratio: NaN when price is 0 (edge case). Impute with median.
    - approval_lag_minutes: NaN when order_approved_at is missing. Impute with median.
    - All other numeric: median imputation.
    - Categorical (seller_state, customer_state): fill with 'unknown'.

    Parameters
    ----------
    X : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        X with no remaining nulls.
    """
    X = X.copy()

    # Categorical fills
    for col in ["seller_state", "customer_state"]:
        if col in X.columns:
            X[col] = X[col].fillna("unknown")

    # Seller history: first-time seller gets conservative prior
    if "seller_historical_late_rate" in X.columns:
        global_late_rate = X["seller_historical_late_rate"].median()
        X["seller_historical_late_rate"] = X["seller_historical_late_rate"].fillna(global_late_rate)
    if "seller_historical_order_count" in X.columns:
        X["seller_historical_order_count"] = X["seller_historical_order_count"].fillna(0)

    # All remaining numerics: median
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())

    return X


# ---------------------------------------------------------------------------
# 7. Train / Test Split
# ---------------------------------------------------------------------------

def temporal_split(df, cutoff="2018-07-01"):
    """Split by order_approved_at. Train < cutoff, test >= cutoff.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'order_approved_at' as datetime.
    cutoff : str
        Date string for the split boundary.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train, test) DataFrames.
    """
    cutoff_dt = pd.Timestamp(cutoff)
    train = df[df["order_approved_at"] < cutoff_dt].copy()
    test = df[df["order_approved_at"] >= cutoff_dt].copy()
    return train, test


# ---------------------------------------------------------------------------
# 8. Full Pipeline
# ---------------------------------------------------------------------------

def build_feature_matrix(data_dir):
    """End-to-end: load → join → engineer → split → clean → output.

    Parameters
    ----------
    data_dir : str or Path
        Path to folder with the 9 Olist CSVs.

    Returns
    -------
    dict with keys:
        X_train, X_test, y_train, y_test : arrays for modeling
        feature_names : list of feature column names
        split_info : dict with train/test counts and late rates
        dropped_columns : dict mapping column name → reason
    """
    # ---- Load ----
    data = load_datasets(data_dir)
    print(f"Loaded {len(data)} tables.")

    # ---- Target ----
    df = build_target(data["orders"])
    print(f"Delivered orders: {len(df):,}  |  Late rate: {df['is_late'].mean():.3f}")

    # ---- Geo pre-processing ----
    geo_unique = aggregate_geolocation(data["geolocation"])
    print(f"Geolocation: {len(data['geolocation']):,} rows → {len(geo_unique):,} unique zips")

    # ---- Train/test split BEFORE feature engineering (prevents seller history leakage) ----
    # We need order_approved_at for the split, so do it on the base df
    # BUT seller history features need to be computed on time-sorted data
    # within each split independently? No — the expanding window + shift(1)
    # handles this: each row only sees prior orders. We split AFTER computing
    # seller history because the expanding window is correctly causal.
    # The split is applied at the end.

    # ---- Feature engineering ----
    print("Engineering features...")

    # 1. Seller reliability (expanding window — respects temporal ordering)
    df = seller_reliability_features(df, data["items"])

    # 2. Shipping complexity (geo distance, product dims, freight ratio)
    df = shipping_complexity_features(
        df, data["items"], data["products"], geo_unique,
        data["sellers"], data["customers"]
    )

    # 3. Order timing
    df = order_timing_features(df)

    # 4. Order composition
    df = order_composition_features(df, data["items"])

    # 5. Payment signals
    df = payment_features(df, data["payments"])

    print(f"Feature engineering done. Shape: {df.shape}")

    # ---- Temporal split ----
    train_df, test_df = temporal_split(df, cutoff="2018-07-01")

    split_info = {
        "train_count": len(train_df),
        "test_count": len(test_df),
        "train_late_rate": train_df["is_late"].mean(),
        "test_late_rate": test_df["is_late"].mean(),
    }
    print(f"\nTrain: {split_info['train_count']:,} orders  |  Late rate: {split_info['train_late_rate']:.3f}")
    print(f"Test:  {split_info['test_count']:,} orders  |  Late rate: {split_info['test_late_rate']:.3f}")

    # ---- Drop leakage & IDs ----
    X_train, y_train = drop_leakage_and_ids(train_df)
    X_test, y_test = drop_leakage_and_ids(test_df)

    # ---- Region encoding (replaces state one-hots) ----
    # 27 state one-hots overfit to period-specific correlations and flip
    # direction across temporal splits. 5 macro-regions are more stable.
    for df_part in [X_train, X_test]:
        if "seller_state" in df_part.columns:
            df_part["seller_region"] = map_state_to_region(df_part["seller_state"])
        if "customer_state" in df_part.columns:
            df_part["customer_region"] = map_state_to_region(df_part["customer_state"])
        # Same-region binary: seller and customer in the same macro-region
        if "seller_region" in df_part.columns and "customer_region" in df_part.columns:
            df_part["same_region"] = (df_part["seller_region"] == df_part["customer_region"]).astype(int)

    # One-hot the 5 regions (10 columns total instead of 50+)
    X_train = pd.get_dummies(X_train, columns=["seller_region", "customer_region"],
                             prefix=["seller_reg", "cust_reg"], dtype=int)
    X_test = pd.get_dummies(X_test, columns=["seller_region", "customer_region"],
                            prefix=["seller_reg", "cust_reg"], dtype=int)

    # Drop raw state columns (now superseded by region)
    for col in ["seller_state", "customer_state"]:
        for df_part in [X_train, X_test]:
            if col in df_part.columns:
                df_part.drop(columns=[col], inplace=True)

    # Align columns — test may have regions not in train and vice versa
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    # ---- Handle nulls ----
    X_train = handle_nulls(X_train)
    X_test = handle_nulls(X_test)

    print(f"\nFinal feature matrix:")
    print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Nulls remaining — train: {X_train.isna().sum().sum()}, test: {X_test.isna().sum().sum()}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(X_train.columns),
        "split_info": split_info,
        "dropped_columns": LEAKAGE_COLUMNS,
    }


# ---------------------------------------------------------------------------
# 9. Baselines
# ---------------------------------------------------------------------------

def compute_baselines(X_train, X_test, y_train, y_test):
    """Compute two baseline classifiers to set a performance floor.

    Baseline 1 — Majority class: always predict 0 (on time).
    Baseline 2 — Single-feature rule: predict late if
                 seller_historical_late_rate > 0.10.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
    y_train, y_test : pd.Series

    Returns
    -------
    dict
        Metrics for both baselines on the TEST set.
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    results = {}

    # --- Baseline 1: Majority class (always predict 0) ---
    y_pred_majority = np.zeros(len(y_test), dtype=int)
    results["majority_class"] = {
        "accuracy":  accuracy_score(y_test, y_pred_majority),
        "precision": precision_score(y_test, y_pred_majority, zero_division=0),
        "recall":    recall_score(y_test, y_pred_majority, zero_division=0),
        "f1":        f1_score(y_test, y_pred_majority, zero_division=0),
    }

    # --- Baseline 2: seller_historical_late_rate > 0.10 ---
    if "seller_historical_late_rate" in X_test.columns:
        y_pred_rule = (X_test["seller_historical_late_rate"] > 0.10).astype(int).values
    else:
        y_pred_rule = np.zeros(len(y_test), dtype=int)

    results["seller_rate_rule"] = {
        "accuracy":  accuracy_score(y_test, y_pred_rule),
        "precision": precision_score(y_test, y_pred_rule, zero_division=0),
        "recall":    recall_score(y_test, y_pred_rule, zero_division=0),
        "f1":        f1_score(y_test, y_pred_rule, zero_division=0),
    }

    return results
