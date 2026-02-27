# Late Delivery Risk Prediction — Olist Marketplace

6.8% of Olist orders arrive after the promised date. When they do, the average review drops from 4.3 to 2.6 stars — the single largest driver of negative reviews on the platform. This project predicts, at payment confirmation, whether an order will arrive late, so ops can pad the delivery window, route to priority fulfilment, or notify the buyer before the damage is done.

## Problem Selection

I evaluated five candidate ML problems against the Olist dataset and selected late delivery prediction based on three criteria: a clean binary target with a concrete intervention point, sufficient signal in pre-prediction features, and an operational hook (someone can act on the output).

**Rejected alternatives and why:**

- **Review score prediction** — redundant. The 1.72-star gap between on-time and late orders means `is_late` is the dominant signal any review model would learn. The intervention window is post-delivery: too late to act.
- **Seller reliability scoring** — a BI problem. Only 1,343 sellers have 10+ orders; no clean ground-truth label exists. A SQL rule (`late_rate > 0.15`) recovers ~80% of the value without ML overhead.
- **Demand forecasting** — no operational hook. Olist doesn't hold inventory, the data has zero demand-side features, and at any actionable granularity most cells contain 0–3 orders.

## Data Findings

**Target:** `is_late = delivered_date.normalize() > estimated_date.normalize()` on 96,470 delivered orders. Both timestamps are truncated to date-only to fix a midnight-boundary artefact that inflated the late rate from 8.1% to 6.8%.

**Temporal split:** train < 2018-07-01 (83,905 orders, 7.1% late), test ≥ 2018-07-01 (12,551 orders, 4.8% late).

**Critical finding — temporal distribution shift.** The monthly late rate swings from 1.2% to 19.2%, likely driven by the Feb–Mar 2018 logistics crisis preceding Brazil's truckers' strike. This causes features like `distance_km` (train AUC 0.60 → test AUC 0.38) and `total_freight` (0.58 → 0.40) to _invert direction_ across the split. Only `seller_historical_late_rate` remains stable (0.61 → 0.57). Five features were dropped as volatile; 28 stable features were retained.

## Model Results (Honest Assessment)

| Model                           | Test AUC-ROC | Test F1 | Oracle F1 |
| ------------------------------- | ------------ | ------- | --------- |
| Majority class (always on-time) | 0.500        | 0.000   | —         |
| Seller rule (rate > 0.10)       | —            | 0.103   | —         |
| **Seller rate alone**           | **0.565**    | —       | **0.110** |
| Logistic Regression             | 0.526        | 0.065   | 0.098     |
| LightGBM (28 features)          | 0.559        | 0.075   | 0.104     |

**The model achieves AUC 0.559 — barely above random.** The raw `seller_historical_late_rate` alone (AUC 0.565) matches the full LightGBM. This is not a modelling failure; it is a data reality. Multivariate features add noise, not signal, because their relationship with lateness inverts across time periods. Precision ≥ 0.20 is mathematically unachievable at a 4.8% base rate with AUC 0.57.

**Where the model works:** sellers with 10+ orders and late rate above 15% (recall 40%, precision 12%). **Where it doesn't:** low-history sellers and the SE→SE route (59% of test orders, recall < 7%).

**Production path:** retrain weekly on a rolling 90-day window, monitor live late rate for >2pp drift, and treat `seller_historical_late_rate > 0.15` as the primary risk flag until carrier-level tracking data becomes available.

## API

FastAPI endpoint with SHAP-based explanations, confidence scoring, and drift monitoring.

```bash
# Start server
uvicorn src.serve:app --host 0.0.0.0 --port 8000

# Or via Docker
docker build -t olist-late-delivery .
docker run -p 8000:8000 olist-late-delivery
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "seller_historical_late_rate": 0.15,
    "seller_historical_order_count": 25,
    "seller_region": "SE",
    "customer_region": "NE",
    "total_price": 150.00,
    "payment_value": 165.50,
    "payment_installments": 3,
    "is_credit_card": 1,
    "is_boleto": 0,
    "n_items": 2,
    "n_sellers": 1,
    "purchase_dow": 2,
    "purchase_month": 7,
    "purchase_hour": 14,
    "approval_lag_minutes": 45.0,
    "max_length_cm": 30,
    "max_height_cm": 15,
    "max_width_cm": 20,
    "volumetric_weight": 1.8
  }'
```

**Response** includes `probability`, `is_late_prediction`, `model_confidence` (LOW/MEDIUM/HIGH based on seller history and route reliability), and `plain_english` explanation driven by SHAP values. `GET /health` returns model version, training late rate, and a drift warning if live predictions diverge >2pp.

## Setup

```bash
pip install -r requirements.txt

# Train models (outputs to models/ and mlruns/)
python src/train.py --model both --experiment-name olist-late-v7

# Sliced error analysis
python src/evaluate.py

# SHAP plots (saves to experiments/shap_plots/)
python src/shap_analysis.py

# Serve
uvicorn src.serve:app --host 0.0.0.0 --port 8000
```

## Repo Structure

```
README.md
Dockerfile                       Minimal serving image
requirements.txt
src/
  train.py                       Training pipeline (LR + LightGBM, MLflow, threshold tuning)
  feature_pipeline.py            Feature engineering (28 stable features, temporal leakage guards)
  evaluate.py                    Sliced error analysis (5 dimensions, blind spot detection)
  shap_analysis.py               SHAP beeswarm + waterfall plots with plain-English explanations
  serve.py                       FastAPI endpoint (/predict, /health)
notebooks/
  Initial_eda.ipynb              EDA and experimentation
models/                          Saved model bundles (.pkl)
experiments/shap_plots/          SHAP visualisations
ai_chat_logs/                    AI tool conversation exports
Dataset/                         Olist CSVs (9 files)
```
