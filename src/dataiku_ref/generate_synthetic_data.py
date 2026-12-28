"""Generates the synthetic credit card transaction dataset.

Produces /data/synthetic_credit_card_transactions.csv:
2,000 cardholders, 100,000 transactions over a 14-day window.
"""
import os
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

RNG_SEED = 42
N_HOLDERS = 2000
N_TRANSACTIONS = 100_000
WINDOW_DAYS = 14

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_PATH = os.path.join(DATA_DIR, "synthetic_credit_card_transactions.csv")

NATIONALITIES = [
    "UAE", "India", "Pakistan", "Philippines", "Egypt", "UK", "USA",
    "Jordan", "Lebanon", "Saudi Arabia", "Nigeria", "France",
]
WORKING_STATUSES = ["Employed", "Self-Employed", "Business Owner", "Retired", "Student"]
CITIES = ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Al Ain", "Ras Al Khaimah", "Fujairah"]

# (business_type, [business names], amount_low, amount_high)
BUSINESS_TYPES = {
    "Grocery": (["Carrefour", "Lulu Hypermarket", "Spinneys", "Union Coop"], 20, 600),
    "Restaurant": (["Applebee's", "Zaatar w Zeit", "Nando's", "Local Bites"], 30, 500),
    "Fuel Station": (["ADNOC", "ENOC", "EPPCO"], 40, 300),
    "Electronics": (["Sharaf DG", "Jumbo Electronics", "Virgin Megastore"], 100, 8000),
    "Fashion": (["Zara", "H&M", "Splash", "Max Fashion"], 50, 3000),
    "Pharmacy": (["Aster Pharmacy", "Life Pharmacy", "Boots"], 15, 400),
    "Travel": (["Emirates Airlines", "Booking.com", "Expedia", "flydubai"], 300, 15000),
    "Entertainment": (["VOX Cinemas", "Dubai Parks", "IMG Worlds"], 50, 1500),
    "Online Retail": (["Amazon.ae", "Noon", "Shein", "AliExpress"], 20, 5000),
    "Utilities": (["DEWA", "Etisalat", "du", "Empower"], 100, 2500),
    "Hotel": (["Atlantis The Palm", "Jumeirah", "Address Hotels", "Rove Hotels"], 400, 12000),
    "Education": (["GEMS Education", "Kaplan", "Udemy", "Coursera"], 100, 20000),
    "ATM/Banking": (["ADCB ATM", "ENBD ATM", "FAB ATM"], 100, 5000),
}
BUSINESS_TYPE_NAMES = list(BUSINESS_TYPES.keys())


def generate_cardholders(rng: np.random.Generator) -> pd.DataFrame:
    genders = rng.choice(["M", "F"], size=N_HOLDERS)
    ages = rng.integers(18, 75, size=N_HOLDERS)
    nationalities = rng.choice(NATIONALITIES, size=N_HOLDERS)
    working_statuses = rng.choice(WORKING_STATUSES, size=N_HOLDERS, p=[0.55, 0.15, 0.1, 0.1, 0.1])
    salaries = rng.lognormal(mean=9.5, sigma=0.6, size=N_HOLDERS).round(2)

    holders = pd.DataFrame({
        "card_holder_id": [f"CH{i:05d}" for i in range(N_HOLDERS)],
        "gender": genders,
        "age": ages,
        "nationality": nationalities,
        "working_status": working_statuses,
        "registered_salary_aed": salaries,
    })
    return holders


def generate_transactions(holders: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    holder_ids = holders["card_holder_id"].values

    # Non-uniform per-holder activity: draw activity weights from a skewed distribution
    activity_weights = rng.gamma(shape=2.0, scale=1.0, size=N_HOLDERS)
    activity_weights = activity_weights / activity_weights.sum()

    chosen_holders = rng.choice(holder_ids, size=N_TRANSACTIONS, p=activity_weights)

    start_date = datetime(2026, 1, 1)
    offsets_seconds = rng.integers(0, WINDOW_DAYS * 24 * 3600, size=N_TRANSACTIONS)
    timestamps = [start_date + timedelta(seconds=int(s)) for s in offsets_seconds]

    business_types = rng.choice(BUSINESS_TYPE_NAMES, size=N_TRANSACTIONS)
    cities = rng.choice(CITIES, size=N_TRANSACTIONS)

    business_names = np.empty(N_TRANSACTIONS, dtype=object)
    amounts = np.empty(N_TRANSACTIONS, dtype=float)
    for btype in BUSINESS_TYPE_NAMES:
        mask = business_types == btype
        count = mask.sum()
        names, low, high = BUSINESS_TYPES[btype]
        business_names[mask] = rng.choice(names, size=count)
        # log-uniform-ish spread within category range, skewed toward the lower end
        amounts[mask] = np.round(rng.triangular(low, low + (high - low) * 0.2, high, size=count), 2)

    transactions = pd.DataFrame({
        "transaction_id": [str(uuid.uuid4()) for _ in range(N_TRANSACTIONS)],
        "card_holder_id": chosen_holders,
        "transaction_datetime": timestamps,
        "place_of_transaction_city": cities,
        "business_name": business_names,
        "business_type": business_types,
        "transaction_amount_aed": amounts,
    })
    transactions = transactions.sort_values("transaction_datetime").reset_index(drop=True)
    return transactions


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    holders = generate_cardholders(rng)
    transactions = generate_transactions(holders, rng)

    merged = transactions.merge(holders, on="card_holder_id", how="left")
    merged = merged[
        [
            "transaction_id", "card_holder_id", "transaction_datetime",
            "place_of_transaction_city", "business_name", "business_type",
            "transaction_amount_aed",
            "gender", "age", "nationality", "working_status", "registered_salary_aed",
        ]
    ]

    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(merged):,} transactions for {N_HOLDERS:,} cardholders")
    print(f"Written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
