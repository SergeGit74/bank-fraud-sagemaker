"""Generates two labeled evaluation sets, kept entirely separate from training data
and from each other:

  data/evaluation_tune.csv  (seed 1042)  used to tune the anomaly threshold
  data/evaluation_test.csv  (seed 3042)  held out; used only for final reported numbers

Each has 10,000 transactions (5% fraud) with `is_fraud_synthetic` (0/1) and
`fraud_pattern` labels, in the same schema as data/new_transactions.csv so they
flow through the normal scoring path. The two sets are independently generated
batches, not halves of one file.

Normal rows follow the training generator's distributions. Fraud rows are
built relative to each holder's real history in the training CSV.
Requires data/synthetic_credit_card_transactions.csv (for holder stats).
"""
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from features import compute_holder_stats
from generate_synthetic_data import BUSINESS_TYPE_NAMES, BUSINESS_TYPES, CITIES

# The two evaluation batches use distinct seeds, and both differ from the
# training data's seed (42). Never reuse a seed across splits.
TUNE_SEED = 1042
TEST_SEED = 3042
SPLITS = {"tune": TUNE_SEED, "test": TEST_SEED}
assert len(set(SPLITS.values())) == len(SPLITS) and 42 not in SPLITS.values()
N_TOTAL = 10_000
FRAUD_RATE = 0.05
EVAL_WINDOW_START = datetime(2026, 1, 15)
EVAL_WINDOW_DAYS = 7
BURST_SIZE = 5

# Share of the fraud rows given to each pattern (must sum to 1).
PATTERN_SHARES = {
    "amount_spike": 0.36,
    "night_owl": 0.24,
    "spike_at_night": 0.20,
    "card_testing_burst": 0.20,
}
# Patterns the current features (amount, hour, per-holder z-score) cannot
# express: a burst of tiny transactions needs velocity features. Evaluation
# reports these separately instead of folding them into the main recall.
KNOWN_GAP_PATTERNS = ("card_testing_burst",)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
HISTORY_DATA_PATH = os.path.join(DATA_DIR, "synthetic_credit_card_transactions.csv")
SPLIT_PATHS = {split: os.path.join(DATA_DIR, f"evaluation_{split}.csv") for split in SPLITS}
# Split-specific transaction id prefixes so ids never collide across the two files.
SPLIT_ID_PREFIXES = {"tune": "EVT", "test": "EVH"}

OUTPUT_COLUMNS = [
    "transaction_id", "card_holder_id", "transaction_datetime",
    "place_of_transaction_city", "business_name", "business_type",
    "transaction_amount_aed", "is_fraud_synthetic", "fraud_pattern",
]


def _pattern_counts(n_fraud: int) -> dict:
    """Splits n_fraud rows across patterns; card_testing_burst is a whole
    number of bursts."""
    n_burst_rows = int(round(n_fraud * PATTERN_SHARES["card_testing_burst"] / BURST_SIZE)) * BURST_SIZE
    remaining = n_fraud - n_burst_rows
    others = {k: v for k, v in PATTERN_SHARES.items() if k != "card_testing_burst"}
    total_share = sum(others.values())
    counts = {k: int(remaining * v / total_share) for k, v in others.items()}
    counts["amount_spike"] += remaining - sum(counts.values())  # rounding remainder
    counts["card_testing_burst"] = n_burst_rows
    return counts


def _random_timestamps(rng, n, hours=None):
    """Random timestamps in the eval window; `hours` optionally pins the hour
    of day (array of ints) while keeping random day/minute/second."""
    days = rng.integers(0, EVAL_WINDOW_DAYS, size=n)
    if hours is None:
        seconds = rng.integers(0, 24 * 3600, size=n)
    else:
        seconds = np.asarray(hours) * 3600 + rng.integers(0, 3600, size=n)
    return [EVAL_WINDOW_START + timedelta(days=int(d), seconds=int(s)) for d, s in zip(days, seconds)]


def _normal_amounts(rng, business_types):
    """Amounts drawn like the training generator (triangular per business type)."""
    amounts = np.empty(len(business_types), dtype=float)
    business_names = np.empty(len(business_types), dtype=object)
    for btype in BUSINESS_TYPE_NAMES:
        mask = business_types == btype
        if not mask.any():
            continue
        names, low, high = BUSINESS_TYPES[btype]
        business_names[mask] = rng.choice(names, size=mask.sum())
        amounts[mask] = np.round(rng.triangular(low, low + (high - low) * 0.2, high, size=mask.sum()), 2)
    return amounts, business_names


def _frame(ids, holders, timestamps, cities, names, btypes, amounts, pattern):
    return pd.DataFrame({
        "transaction_id": ids,
        "card_holder_id": holders,
        "transaction_datetime": timestamps,
        "place_of_transaction_city": cities,
        "business_name": names,
        "business_type": btypes,
        "transaction_amount_aed": amounts,
        "is_fraud_synthetic": 0 if pattern == "normal" else 1,
        "fraud_pattern": pattern,
    })


def _normal_rows(rng, n, holder_ids):
    btypes = rng.choice(BUSINESS_TYPE_NAMES, size=n)
    amounts, names = _normal_amounts(rng, btypes)
    return _frame(
        [None] * n, rng.choice(holder_ids, size=n), _random_timestamps(rng, n),
        rng.choice(CITIES, size=n), names, btypes, amounts, "normal",
    )


def _spike_rows(rng, n, holder_ids, stats, pattern, night):
    """Amounts far above the holder's own mean (8-20 std devs); optionally at night."""
    holders = rng.choice(holder_ids, size=n)
    holder_stats = stats.loc[holders]
    k = rng.uniform(8, 20, size=n)
    amounts = np.round(holder_stats["holder_avg_amount"].values + k * holder_stats["holder_std_amount"].values, 2)
    btypes = rng.choice(BUSINESS_TYPE_NAMES, size=n)
    names = np.array([rng.choice(BUSINESS_TYPES[b][0]) for b in btypes], dtype=object)
    hours = rng.integers(2, 5, size=n) if night else None
    return _frame(
        [None] * n, holders, _random_timestamps(rng, n, hours),
        rng.choice(CITIES, size=n), names, btypes, amounts, pattern,
    )


def _night_owl_rows(rng, n, holder_ids):
    """Ordinary amounts at 02:00-04:59. NOTE: training hours are uniform, so
    this is not actually unusual to models trained on it; kept as a check."""
    btypes = rng.choice(BUSINESS_TYPE_NAMES, size=n)
    amounts, names = _normal_amounts(rng, btypes)
    return _frame(
        [None] * n, rng.choice(holder_ids, size=n),
        _random_timestamps(rng, n, rng.integers(2, 5, size=n)),
        rng.choice(CITIES, size=n), names, btypes, amounts, "night_owl",
    )


def _burst_rows(rng, n_rows, holder_ids):
    """Bursts of BURST_SIZE tiny (1-5 AED) online purchases minutes apart, at
    01:00-03:59, on one holder's card."""
    n_bursts = n_rows // BURST_SIZE
    frames = []
    for holder in rng.choice(holder_ids, size=n_bursts):
        start = _random_timestamps(rng, 1, rng.integers(1, 4, size=1))[0]
        gaps = np.cumsum(rng.integers(1, 5, size=BURST_SIZE))  # minutes
        timestamps = [start + timedelta(minutes=int(g)) for g in gaps]
        frames.append(_frame(
            [None] * BURST_SIZE, [holder] * BURST_SIZE, timestamps,
            [rng.choice(CITIES)] * BURST_SIZE,
            list(rng.choice(BUSINESS_TYPES["Online Retail"][0], size=BURST_SIZE)),
            ["Online Retail"] * BURST_SIZE,
            np.round(rng.uniform(1, 5, size=BURST_SIZE), 2), "card_testing_burst",
        ))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OUTPUT_COLUMNS)


def generate_evaluation_data(history_df: pd.DataFrame, rng: np.random.Generator,
                             n_total: int = N_TOTAL, fraud_rate: float = FRAUD_RATE,
                             id_prefix: str = "EV") -> pd.DataFrame:
    """Builds the labeled evaluation frame from the training history's holders."""
    stats = compute_holder_stats(history_df).set_index("card_holder_id")
    # holders with a single training row have no std; give them the average std
    stats["holder_std_amount"] = stats["holder_std_amount"].where(
        stats["holder_std_amount"] > 0, stats["holder_std_amount"].mean()
    )
    holder_ids = stats.index.values

    n_fraud = int(round(n_total * fraud_rate))
    counts = _pattern_counts(n_fraud)
    n_normal = n_total - sum(counts.values())

    df = pd.concat([
        _normal_rows(rng, n_normal, holder_ids),
        _spike_rows(rng, counts["amount_spike"], holder_ids, stats, "amount_spike", night=False),
        _night_owl_rows(rng, counts["night_owl"], holder_ids),
        _spike_rows(rng, counts["spike_at_night"], holder_ids, stats, "spike_at_night", night=True),
        _burst_rows(rng, counts["card_testing_burst"], holder_ids),
    ], ignore_index=True)

    df["transaction_datetime"] = pd.to_datetime(df["transaction_datetime"])
    df = df.sort_values("transaction_datetime", kind="stable").reset_index(drop=True)
    df["transaction_id"] = [f"{id_prefix}{i:06d}" for i in range(len(df))]
    return df[OUTPUT_COLUMNS]


def main():
    if not os.path.exists(HISTORY_DATA_PATH):
        print(
            f"ERROR: Historical transaction data not found at {HISTORY_DATA_PATH}.\n"
            "Run 'python src/generate_synthetic_data.py' first."
        )
        sys.exit(1)

    history_df = pd.read_csv(HISTORY_DATA_PATH, parse_dates=["transaction_datetime"])
    for split, seed in SPLITS.items():
        df = generate_evaluation_data(
            history_df, np.random.default_rng(seed), id_prefix=SPLIT_ID_PREFIXES[split]
        )
        df.to_csv(SPLIT_PATHS[split], index=False)

        print(f"[{split}] seed={seed}: generated {len(df):,} evaluation transactions "
              f"({int(df['is_fraud_synthetic'].sum()):,} labeled fraud)")
        print(df["fraud_pattern"].value_counts().to_string())
        print(f"[{split}] written to: {SPLIT_PATHS[split]}\n")


if __name__ == "__main__":
    main()
