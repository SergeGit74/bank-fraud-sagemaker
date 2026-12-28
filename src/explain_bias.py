"""Pre-training bias metrics + TreeSHAP. Runs locally or as a SageMaker Processing job (same file).
Replaces SageMaker Clarify (see src/clarify_bias.py: Clarify returned 'maintenance mode, not available to new customers').

Bias metrics follow Clarify's published pre-training definitions. Facet d = the focal (sensitive) group, a = everyone else.
  CI  = (n_a - n_d) / (n_a + n_d)             class imbalance
  DPL = q_a - q_d, q = P(label=1 | group)     difference in proportions of labels
  KL  = sum_y P_a(y) log(P_a(y) / P_d(y))     KL divergence of label distributions
  JS  = 0.5 KL(P_a||P) + 0.5 KL(P_d||P), P = (P_a+P_d)/2
Focal groups: gender == F, age >= 60, nationality == UAE.  Label = fraud (1).
SHAP: exact TreeSHAP via LightGBM pred_contrib=True, only if a model.txt is supplied.
Paths: Processing job uses /opt/ml/processing/{input,model,output}; locally pass --input/--model/--output.
"""
import argparse, os, subprocess, sys
import numpy as np, pandas as pd

FEATURES = ["transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder"]
FACETS = [("gender", lambda s: s == "F", "gender == F"), ("age", lambda s: s >= 60, "age >= 60"),
          ("nationality", lambda s: s == "UAE", "nationality == UAE")]


def _kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


def bias_metrics(df):
    rows = []
    y = df["label"].to_numpy()
    for col, is_d, desc in FACETS:
        d = is_d(df[col]).to_numpy()
        n_d, n_a = int(d.sum()), int((~d).sum())
        q_d, q_a = y[d].mean(), y[~d].mean()
        Pa, Pd = np.array([1 - q_a, q_a]), np.array([1 - q_d, q_d]); P = (Pa + Pd) / 2
        rows.append({"facet": desc, "n_focal": n_d, "n_rest": n_a, "fraud_rate_focal": q_d, "fraud_rate_rest": q_a,
                     "CI": (n_a - n_d) / (n_a + n_d), "DPL": q_a - q_d, "KL": _kl(Pa, Pd),
                     "JS": 0.5 * _kl(Pa, P) + 0.5 * _kl(Pd, P)})
    return pd.DataFrame(rows)


def shap_values(df, model_path, n_sample, seed):
    try:
        import lightgbm as lgb
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.5.0"])
        import lightgbm as lgb
    booster = lgb.Booster(model_file=model_path)
    s = df.sample(min(n_sample, len(df)), random_state=seed).reset_index(drop=True)
    contrib = booster.predict(s[FEATURES], pred_contrib=True)          # n x (3 features + expected value)
    sv = pd.DataFrame(contrib[:, :3], columns=[f"shap_{f}" for f in FEATURES])
    raw = booster.predict(s[FEATURES], raw_score=True)
    assert np.allclose(contrib.sum(axis=1), raw, atol=1e-6), "SHAP additivity check failed"
    out = pd.concat([s[["transaction_id"] + FEATURES], sv], axis=1)
    out["shap_base_value"] = contrib[:, 3]
    summ = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(contrib[:, :3]).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    return out, summ


if __name__ == "__main__":
    P = "/opt/ml/processing"
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=f"{P}/input/test.csv" if os.path.exists(P) else "data/test.csv")
    ap.add_argument("--model", default=f"{P}/model/model.txt" if os.path.exists(P) else "")
    ap.add_argument("--output", default=f"{P}/output" if os.path.exists(P) else "reports")
    ap.add_argument("--shap-sample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)
    df = pd.read_csv(a.input)
    bm = bias_metrics(df); bm.to_csv(os.path.join(a.output, "bias_metrics.csv"), index=False)
    print("BIAS_METRICS rows=%d" % len(df)); print(bm.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    if a.model and os.path.exists(a.model):
        sv, summ = shap_values(df, a.model, a.shap_sample, a.seed)
        sv.to_csv(os.path.join(a.output, "shap_values.csv"), index=False); summ.to_csv(os.path.join(a.output, "shap_summary.csv"), index=False)
        print("SHAP_SUMMARY (additivity check passed)"); print(summ.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    else:
        print("SHAP skipped: no model artifact supplied")
