"""Processing job: exact TreeSHAP (pred_contrib) for exactly the rows in top10.csv, using the registry model.tar.gz."""
import os, subprocess, sys, tarfile
import numpy as np, pandas as pd
try: import lightgbm as lgb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.5.0"]); import lightgbm as lgb
P = "/opt/ml/processing"; F = ["transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder"]
tarfile.open(f"{P}/model/model.tar.gz").extractall("/tmp/m")
b = lgb.Booster(model_file="/tmp/m/model.txt"); df = pd.read_csv(f"{P}/input/top10.csv"); assert len(df) == 10
c = b.predict(df[F], pred_contrib=True); raw = b.predict(df[F], raw_score=True)
assert np.allclose(c.sum(axis=1), raw, atol=1e-6), "additivity failed"
out = df[["transaction_id"] + F].copy(); out["model_score"] = b.predict(df[F]); out["score_in_scored_csv"] = df["score"]
for i, f in enumerate(F): out[f"shap_{f}"] = c[:, i]
out["shap_base_value"] = c[:, 3]
assert np.allclose(out.model_score, out.score_in_scored_csv, atol=1e-6), "score mismatch vs scored.csv"
os.makedirs(f"{P}/output", exist_ok=True); out.to_csv(f"{P}/output/shap_top10.csv", index=False)
print("SHAP_TOP10 rows", len(out), "additivity OK; model score == scored.csv score OK")
print(out.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
