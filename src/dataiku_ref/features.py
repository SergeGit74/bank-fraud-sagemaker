"""Shared feature engineering logic used by both training and scoring.

Keeping this in one place ensures the batch scoring script computes
features identically to how the models were trained.
"""
import numpy as np
import pandas as pd


FEATURE_COLUMNS = ["transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder"]


def to_anomaly_score(decision_values, scale: float) -> np.ndarray:
    """Maps a model's decision_function output to an anomaly score in (0, 1).

    Higher means more anomalous. This is a monotone squashing of the model's raw
    score, NOT a calibrated probability: ordinary transactions sit well above 0, so
    the value should not be read as "the chance this is fraud". Use it to rank
    transactions and compare against an empirically chosen threshold.

    sklearn outlier-detector convention: decision_function is negative for anomalies,
    positive for inliers. `scale` is the std-dev of decision_function on the training
    set, used to normalize before applying the sigmoid.
    """
    decision_values = np.asarray(decision_values, dtype=float)
    return 1.0 / (1.0 + np.exp(decision_values / (scale + 1e-9)))


def compute_holder_stats(history_df: pd.DataFrame) -> pd.DataFrame:
    """Per-cardholder mean/std of transaction_amount_aed, computed from history."""
    stats = (
        history_df.groupby("card_holder_id")["transaction_amount_aed"]
        .agg(holder_avg_amount="mean", holder_std_amount="std")
        .reset_index()
    )
    stats["holder_std_amount"] = stats["holder_std_amount"].fillna(0.0)
    return stats


def build_features(df: pd.DataFrame, holder_stats: pd.DataFrame) -> pd.DataFrame:
    """Builds the model feature vector for each transaction in df.

    df must contain: transaction_datetime, transaction_amount_aed, card_holder_id
    holder_stats must contain: card_holder_id, holder_avg_amount, holder_std_amount
    """
    out = df.merge(holder_stats, on="card_holder_id", how="left")

    # Cardholders with no history fall back to the global average/std
    global_avg = holder_stats["holder_avg_amount"].mean()
    global_std = holder_stats["holder_std_amount"].mean()
    out["holder_avg_amount"] = out["holder_avg_amount"].fillna(global_avg)
    out["holder_std_amount"] = out["holder_std_amount"].fillna(global_std)

    out["transaction_datetime"] = pd.to_datetime(out["transaction_datetime"])
    out["hour_of_day"] = out["transaction_datetime"].dt.hour

    out["amount_zscore_by_holder"] = (
        (out["transaction_amount_aed"] - out["holder_avg_amount"])
        / (out["holder_std_amount"] + 1e-6)
    )

    return out


def build_feature_matrix(df: pd.DataFrame, holder_stats: pd.DataFrame) -> pd.DataFrame:
    """Returns just the feature columns, in fixed order, ready for model input."""
    featured = build_features(df, holder_stats)
    return featured[FEATURE_COLUMNS]
