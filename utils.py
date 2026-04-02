from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier


PLATFORMS = ("Blinkit", "BigBasket")
MODEL_FEATURES = [
    "recency_days",
    "order_frequency_30d",
    "avg_basket_value",
    "session_duration_min",
    "discount_usage_rate",
    "payment_cod",
    "category_diversity",
    "tenure_months",
    "day_of_week_activity",
    "platform_blinkit",
]


def _resolve_platforms(
    n: int,
    rng: np.random.Generator,
    platform_filter: str | None = None,
) -> np.ndarray:
    if platform_filter in PLATFORMS:
        return np.full(n, platform_filter, dtype=object)
    return rng.choice(PLATFORMS, size=n, p=[0.5, 0.5]).astype(object)


def _target_mean_lognormal_mu(target_mean: float, sigma: float) -> float:
    return float(np.log(target_mean) - (sigma**2) / 2.0)


def _solve_intercept(raw_score: np.ndarray, target_rate: float = 0.22) -> float:
    low, high = -14.0, 14.0
    for _ in range(80):
        midpoint = (low + high) / 2.0
        mean_rate = float(expit(raw_score + midpoint).mean())
        if mean_rate > target_rate:
            high = midpoint
        else:
            low = midpoint
    return float((low + high) / 2.0)


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    feature_frame = pd.DataFrame(
        {
            "recency_days": df["recency_days"].astype(float),
            "order_frequency_30d": df["order_frequency_30d"].astype(float),
            "avg_basket_value": df["avg_basket_value"].astype(float),
            "session_duration_min": df["session_duration_min"].astype(float),
            "discount_usage_rate": df["discount_usage_rate"].astype(float),
            "payment_cod": df["payment_cod"].astype(float),
            "category_diversity": df["category_diversity"].astype(float),
            "tenure_months": df["tenure_months"].astype(float),
            "day_of_week_activity": df["day_of_week_activity"].astype(float),
            "platform_blinkit": (df["platform"] == "Blinkit").astype(float),
        }
    )
    return feature_frame[MODEL_FEATURES]


def compute_churn_probability(df: pd.DataFrame) -> np.ndarray:
    weekend_activity = df["day_of_week_activity"].isin([5, 6]).astype(float).to_numpy()
    platform_blinkit = (df["platform"] == "Blinkit").astype(float).to_numpy()
    recency = df["recency_days"].astype(float).to_numpy()
    frequency = df["order_frequency_30d"].astype(float).to_numpy()
    basket = df["avg_basket_value"].astype(float).to_numpy()
    session_duration = df["session_duration_min"].astype(float).to_numpy()
    discount_usage = df["discount_usage_rate"].astype(float).to_numpy()
    payment_cod = df["payment_cod"].astype(float).to_numpy()
    category_diversity = df["category_diversity"].astype(float).to_numpy()
    tenure = df["tenure_months"].astype(float).to_numpy()

    raw_score = (
        0.060 * recency
        - 0.300 * frequency
        - 0.0022 * basket
        - 0.038 * session_duration
        + 1.150 * discount_usage
        + 0.350 * payment_cod
        - 0.120 * category_diversity
        - 0.060 * tenure
        + 0.120 * weekend_activity
        + 0.100 * platform_blinkit
        + 0.350 * ((discount_usage > 0.58) & (frequency < 5)).astype(float)
        + 0.320 * ((recency > 32) & (tenure < 6)).astype(float)
    )
    intercept = _solve_intercept(raw_score, target_rate=0.22)
    return expit(raw_score + intercept)


def generate_customers(
    n: int,
    seed: int,
    platform_filter: str | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    platforms = _resolve_platforms(n, rng, platform_filter)
    blinkit_mask = platforms == "Blinkit"
    bigbasket_mask = platforms == "BigBasket"

    recency_days = np.empty(n)
    recency_days[blinkit_mask] = np.ceil(rng.exponential(scale=20, size=blinkit_mask.sum()))
    recency_days[bigbasket_mask] = np.ceil(rng.exponential(scale=33.33, size=bigbasket_mask.sum()))

    order_frequency_30d = np.empty(n)
    order_frequency_30d[blinkit_mask] = rng.poisson(8, size=blinkit_mask.sum())
    order_frequency_30d[bigbasket_mask] = rng.poisson(4, size=bigbasket_mask.sum())

    blinkit_mu = _target_mean_lognormal_mu(target_mean=350, sigma=0.4)
    bigbasket_mu = _target_mean_lognormal_mu(target_mean=900, sigma=0.5)
    avg_basket_value = np.empty(n)
    avg_basket_value[blinkit_mask] = rng.lognormal(
        mean=blinkit_mu,
        sigma=0.4,
        size=blinkit_mask.sum(),
    )
    avg_basket_value[bigbasket_mask] = rng.lognormal(
        mean=bigbasket_mu,
        sigma=0.5,
        size=bigbasket_mask.sum(),
    )

    session_duration_min = np.clip(rng.normal(12, 5, size=n), 2, 40)
    discount_usage_rate = rng.beta(2, 5, size=n)
    payment_cod = rng.binomial(1, 0.3, size=n)
    category_diversity = np.clip(rng.poisson(3, size=n) + 1, 1, 8)
    tenure_months = rng.integers(1, 25, size=n)
    day_of_week_activity = rng.integers(0, 7, size=n)

    df = pd.DataFrame(
        {
            "platform": platforms,
            "recency_days": np.clip(recency_days, 1, 90).astype(int),
            "order_frequency_30d": np.clip(order_frequency_30d, 0, 25).astype(int),
            "avg_basket_value": np.round(np.clip(avg_basket_value, 80, 2200), 2),
            "session_duration_min": np.round(session_duration_min, 1),
            "discount_usage_rate": np.round(np.clip(discount_usage_rate, 0.01, 0.95), 3),
            "payment_cod": payment_cod.astype(int),
            "category_diversity": category_diversity.astype(int),
            "tenure_months": tenure_months.astype(int),
            "day_of_week_activity": day_of_week_activity.astype(int),
        }
    )
    churn_probability = compute_churn_probability(df)
    df["churn_label"] = rng.binomial(1, churn_probability).astype(int)
    prefix = np.where(df["platform"] == "Blinkit", "BLI", "BIG")
    counts = df.groupby("platform").cumcount() + 1
    df["customer_id"] = prefix + "-" + counts.astype(str).str.zfill(5)

    ordered = df[
        [
            "customer_id",
            "platform",
            "recency_days",
            "order_frequency_30d",
            "avg_basket_value",
            "session_duration_min",
            "discount_usage_rate",
            "payment_cod",
            "category_diversity",
            "tenure_months",
            "day_of_week_activity",
            "churn_label",
        ]
    ].copy()
    return ordered


def _extract_shap_matrix(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[-1])
    values = np.asarray(shap_values)
    if values.ndim == 3:
        return values[:, :, -1]
    return values


def get_shap_values(df: pd.DataFrame) -> dict[str, float]:
    import shap

    feature_frame = prepare_model_frame(df)
    target = df["churn_label"].astype(int).to_numpy()
    if np.unique(target).size < 2:
        return {feature: 0.0 for feature in feature_frame.columns}

    model = RandomForestClassifier(
        n_estimators=240,
        max_depth=6,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=42,
    )
    model.fit(feature_frame, target)
    explainer = shap.TreeExplainer(model)
    shap_matrix = _extract_shap_matrix(explainer.shap_values(feature_frame))
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    return {
        feature: float(value)
        for feature, value in zip(feature_frame.columns, mean_abs, strict=False)
    }


def simulate_rl_action(
    churn_prob: float,
    customer_state: dict[str, Any],
) -> dict[str, Any]:
    avg_basket = float(customer_state.get("avg_basket_value", 0.0))
    frequency = float(customer_state.get("order_frequency_30d", 0.0))
    discount_usage = float(customer_state.get("discount_usage_rate", 0.0))
    tenure = float(customer_state.get("tenure_months", 0.0))
    recency = float(customer_state.get("recency_days", 0.0))
    platform = customer_state.get("platform", "Blinkit")

    if churn_prob < 0.22:
        action = "No Intervention"
        base_uplift = 0.0
    elif churn_prob < 0.40:
        if avg_basket >= 700 and discount_usage < 0.4:
            action = "Free Delivery Pass"
            base_uplift = 18 + 0.05 * avg_basket
        else:
            action = "Smart Bundle Recommendation"
            base_uplift = 10 + 0.03 * avg_basket
    elif churn_prob < 0.65:
        if discount_usage >= 0.45:
            action = "10% Retention Coupon"
            base_uplift = 24 + 0.07 * avg_basket
        else:
            action = "Loyalty Points Booster"
            base_uplift = 20 + 0.05 * avg_basket
    else:
        if recency > 30 or tenure < 6:
            action = "Win-back Cashback"
            base_uplift = 38 + 0.09 * avg_basket
        else:
            action = "Priority Slot + Voucher"
            base_uplift = 34 + 0.08 * avg_basket

    engagement_factor = 1 + min(frequency / 20.0, 0.35)
    discount_penalty = 1 - min(discount_usage * 0.15, 0.10)
    platform_factor = 1.06 if platform == "Blinkit" else 1.00
    expected_uplift = base_uplift * churn_prob * engagement_factor * discount_penalty * platform_factor
    return {
        "action": action,
        "expected_clv_uplift": round(float(expected_uplift), 2),
    }


def compute_delivery_zones(n_zones: int = 9) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42 + n_zones)
    named_zones = [
        "Koramangala",
        "Indiranagar",
        "Whitefield",
        "HSR Layout",
        "Hebbal",
        "JP Nagar",
        "Marathahalli",
        "Yelahanka",
        "Electronic City",
    ]
    zones: list[dict[str, Any]] = []
    for idx in range(n_zones):
        zone_name = named_zones[idx] if idx < len(named_zones) else f"Zone {idx + 1}"
        demand_index = float(np.round(rng.uniform(0.65, 1.45), 2))
        rider_utilization = float(np.round(rng.uniform(58, 96), 1))
        order_backlog = int(rng.integers(18, 110))
        avg_eta_min = float(np.round(rng.uniform(9.5, 22.0), 1))
        stockout_risk = float(np.round(rng.uniform(0.04, 0.28), 2))
        retention_impact = float(
            np.round((avg_eta_min - 10.0) * 1.9 + stockout_risk * 30 + max(rider_utilization - 80, 0) * 0.4, 1)
        )
        if avg_eta_min > 16:
            recommendation = "Add micro-fulfillment capacity"
        elif rider_utilization > 88:
            recommendation = "Rebalance riders across adjacent zones"
        elif stockout_risk > 0.2:
            recommendation = "Tighten replenishment cadence"
        else:
            recommendation = "Hold current plan"

        zones.append(
            {
                "zone_id": idx + 1,
                "zone_name": zone_name,
                "demand_index": demand_index,
                "rider_utilization": rider_utilization,
                "order_backlog": order_backlog,
                "avg_eta_min": avg_eta_min,
                "stockout_risk": stockout_risk,
                "retention_impact": retention_impact,
                "recommended_action": recommendation,
            }
        )
    return zones
