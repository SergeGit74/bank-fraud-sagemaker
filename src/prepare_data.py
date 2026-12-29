"""Phase 1: build the labeled splits locally (reusing the Dataiku project's generators + feature logic).

history  (seed 42,   100k rows, Jan 1-14, unlabeled)  -> per-holder amount mean/std
train    (seed 1042, tune set, first 70% by time)      } Dataiku's labeled tune set, split by time
valid    (seed 1042, tune set, last 30% by time)       }
test     (seed 3042, Dataiku's test set, window shifted +7 days so it is strictly later)
new_batch(seed 5042, window shifted +14 days)          used for drift (Phase 4): the "stable" case
new_batch_shifted (seed 6042, window +14 days, then a DELIBERATE, DOCUMENTED shift applied):
    1. every transaction_amount_aed is multiplied by 1.30 (amounts inflated by 30%)
    2. a random 30% of rows (seed 6042) get their hour moved to 00:00-05:59 (more night-time activity)
    Labels are left as generated; this batch exists only to show PSI flagging input drift.

Features (same 3 as Dataiku): transaction_amount_aed, hour_of_day, amount_zscore_by_holder.
z-score uses only history statistics, all of which are earlier than every labeled row (asserted).
"""
import os, sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataiku_ref"))
import generate_synthetic_data as gsd
import generate_evaluation_data as ged
from features import FEATURE_COLUMNS, compute_holder_stats

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
HIST_SEED, TUNE_SEED, TEST_SEED, NEW_SEED, SHIFT_SEED = 42, 1042, 3042, 5042, 6042
SHIFT_AMOUNT_FACTOR, SHIFT_NIGHT_SHARE = 1.30, 0.30
TRAIN_FRAC = 0.70
DEMO = ["gender", "age", "nationality"]          # not model features; kept for bias analysis (Phase 4)
KEEP = ["transaction_id", "card_holder_id", "transaction_datetime", "business_type", "fraud_pattern",
        "is_fraud_synthetic"] + FEATURE_COLUMNS + DEMO


def labeled(history, seed, shift_days, prefix):
    ged.EVAL_WINDOW_START = datetime(2026, 1, 15) + timedelta(days=shift_days)  # generator reads this global at call time
    return ged.generate_evaluation_data(history, np.random.default_rng(seed), id_prefix=prefix)


def apply_shift(df, seed):
    """Deliberate drift: amounts x1.30 and 30% of rows moved to night hours (0-5)."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    df["transaction_amount_aed"] = (df["transaction_amount_aed"] * SHIFT_AMOUNT_FACTOR).round(2)
    pick = rng.random(len(df)) < SHIFT_NIGHT_SHARE
    ts = pd.to_datetime(df["transaction_datetime"])
    new_hour = rng.integers(0, 6, size=len(df))
    moved = ts.dt.normalize() + pd.to_timedelta(new_hour, unit="h") + (ts - ts.dt.floor("h"))
    df["transaction_datetime"] = ts.where(~pick, moved)
    return df


MIN_HISTORY_TXNS = 3


def featurize(df, stats, holders, global_std):
    """Same 3 features as Dataiku, but with a DIFFERENT z-score denominator rule (deliberate deviation from
    the Dataiku repo's features.py, which is left unchanged): if a holder's history std is 0 or the holder has
    fewer than MIN_HISTORY_TXNS history transactions, use the GLOBAL std of all history amounts instead of
    ~0 (Dataiku divides by std + 1e-6, giving z-scores up to ~1e10). Holders with no history use global mean too.
    Holder mean is unchanged."""
    out = df.merge(stats, on="card_holder_id", how="left")
    global_mean = stats["holder_avg_amount"].mean()  # same fallback mean as Dataiku
    out["holder_avg_amount"] = out["holder_avg_amount"].fillna(global_mean)
    bad = out["holder_std_amount"].isna() | (out["holder_std_amount"] <= 0) | (out["history_txns"].fillna(0) < MIN_HISTORY_TXNS)
    out["z_std_used"] = out["holder_std_amount"].where(~bad, global_std)
    out["transaction_datetime"] = pd.to_datetime(out["transaction_datetime"])
    out["hour_of_day"] = out["transaction_datetime"].dt.hour
    out["amount_zscore_by_holder"] = (out["transaction_amount_aed"] - out["holder_avg_amount"]) / out["z_std_used"]
    print(f"  z-score fallback to global std on {bad.mean():.4%} of rows")
    f = out.merge(holders[["card_holder_id"] + DEMO], on="card_holder_id", how="left")
    return f[KEEP]


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(HIST_SEED)
    holders = gsd.generate_cardholders(rng)
    history = gsd.generate_transactions(holders, rng)
    history["transaction_datetime"] = pd.to_datetime(history["transaction_datetime"])
    stats = compute_holder_stats(history)
    stats = stats.merge(history.groupby('card_holder_id').size().rename('history_txns').reset_index(), on='card_holder_id')
    global_std = float(history['transaction_amount_aed'].std())
    print(f'global history std of amounts: {global_std:.2f}; holders with <{MIN_HISTORY_TXNS} history txns or std 0: {int(((stats.history_txns < MIN_HISTORY_TXNS) | (stats.holder_std_amount <= 0)).sum())} of {len(stats)}')
    print(f"history: {len(history):,} rows, {history.transaction_datetime.min()} .. {history.transaction_datetime.max()}")

    tune = labeled(history, TUNE_SEED, 0, "EVT")
    test = labeled(history, TEST_SEED, 7, "EVH")
    new = labeled(history, NEW_SEED, 14, "EVN")
    shifted = apply_shift(labeled(history, SHIFT_SEED, 14, "EVS"), SHIFT_SEED)
    for name, d in [("tune", tune), ("test", test), ("new", new), ("shifted", shifted)]:  # leakage guard
        assert history.transaction_datetime.max() < d.transaction_datetime.min(), name

    tune = tune.sort_values("transaction_datetime", kind="stable").reset_index(drop=True)
    cut = int(len(tune) * TRAIN_FRAC)
    splits = {"train": tune.iloc[:cut], "validation": tune.iloc[cut:], "test": test, "new_batch": new, "new_batch_shifted": shifted}
    assert splits["train"].transaction_datetime.max() <= splits["validation"].transaction_datetime.min() < test.transaction_datetime.min()

    print(f"{'split':<11}{'rows':>7}{'fraud':>7}{'fraud_rate':>12}  window")
    for name, d in splits.items():
        out = featurize(d, stats, holders, global_std)
        out = out.rename(columns={"is_fraud_synthetic": "label"})
        out.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
        print(f"{name:<11}{len(out):>7,}{int(out.label.sum()):>7,}{out.label.mean():>12.4f}  "
              f"{pd.to_datetime(out.transaction_datetime).min():%Y-%m-%d %H:%M} .. {pd.to_datetime(out.transaction_datetime).max():%Y-%m-%d %H:%M}")
        assert out[FEATURE_COLUMNS].notna().all().all()
    print("fraud patterns per split:")
    print(pd.DataFrame({k: v.fraud_pattern.value_counts() for k, v in splits.items()}).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
