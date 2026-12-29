"""Batch scoring as a SageMaker Processing job (replaces Batch Transform, whose ml.m5.large quota is 0).
Loads the approved registry model's model.tar.gz (/opt/ml/processing/model/model.tar.gz), scores test.csv,
checks row count + score distribution, writes scored.csv. Threshold = the one stored in the model's evaluation.json
(chosen on validation, see train.py)."""
import json, os, subprocess, sys, tarfile
import numpy as np, pandas as pd
try: import lightgbm as lgb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.5.0"]); import lightgbm as lgb
P = "/opt/ml/processing"; FEATURES = ["transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder"]
tarfile.open(f"{P}/model/model.tar.gz").extractall("/tmp/m")
booster = lgb.Booster(model_file="/tmp/m/model.txt"); thr = json.load(open("/tmp/m/evaluation.json"))["threshold"]
df = pd.read_csv(f"{P}/input/test.csv")
df["score"] = booster.predict(df[FEATURES]); df["flagged"] = (df["score"] >= thr).astype(int)
assert len(df) == 10000 and df["score"].between(0, 1).all() and df["score"].notna().all(), "sanity check failed"
os.makedirs(f"{P}/output", exist_ok=True); df.to_csv(f"{P}/output/scored.csv", index=False)
print(f"SCORED rows_in=10000 rows_out={len(df)} threshold={thr}")
print("SCORE_QUANTILES", json.dumps({str(q): round(float(df.score.quantile(q)), 6) for q in [0, .1, .25, .5, .75, .9, .95, .99, 1]}))
print("FLAGGED", int(df.flagged.sum()), f"alert_rate={df.flagged.mean():.4f}")
print("MEAN_SCORE_BY_LABEL", df.groupby("label").score.mean().round(6).to_dict())
