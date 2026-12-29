"""PSI per feature, reference = train, vs new_batch (stable case) and new_batch_shifted (deliberately drifted).
PSI logic copied from the Dataiku recipe compute_drift_report.py (10 quantile bins from the reference, clip 1e-4,
status: <0.10 stable, <0.25 moderate, else major). Runs locally or as a SageMaker Processing job (same file).
Processing paths: /opt/ml/processing/input/<name>/<name>.csv -> /opt/ml/processing/output."""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import ks_2samp

FEATURES = ["transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder"]
MIN_ROWS = 1000

def psi(r, n, bins=10):
    r, n = r.dropna(), n.dropna()
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(r, edges)[0] / len(r)
    pn = np.histogram(n, edges)[0] / len(n)
    pr, pn = np.clip(pr, 1e-4, None), np.clip(pn, 1e-4, None)
    return float(np.sum((pn - pr) * np.log(pn / pr)))

def find(d, name):
    for c in (os.path.join(d, f"{name}.csv"), os.path.join(d, name, f"{name}.csv")):  # flat (local) or one subfolder per input (Processing)
        if os.path.exists(c): return c
    raise FileNotFoundError(name)

if __name__ == "__main__":
    P = "/opt/ml/processing"; proc = os.path.exists(P)
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=f"{P}/input" if proc else "data")
    ap.add_argument("--output-dir", default=f"{P}/output" if proc else "reports")
    a = ap.parse_args(); os.makedirs(a.output_dir, exist_ok=True)
    ref = pd.read_csv(find(a.input_dir, "train"))[FEATURES]
    rows = []
    for batch in ["new_batch", "new_batch_shifted"]:
        new = pd.read_csv(find(a.input_dir, batch))[FEATURES]
        for f in FEATURES:
            v = psi(ref[f], new[f]); p99 = ref[f].quantile(0.99)
            rows.append({"reference": "train", "batch": batch, "feature": f, "rows": len(new), "enough_rows": len(new) >= MIN_ROWS,
                         "psi": v, "train_mean": ref[f].mean(), "batch_mean": new[f].mean(),
                         "tail_share_above_train_p99": float((new[f] > p99).mean()),
                         "ks_stat": float(ks_2samp(ref[f].dropna(), new[f].dropna()).statistic),
                         "ks_pvalue": float(ks_2samp(ref[f].dropna(), new[f].dropna()).pvalue),
                         "mean_rel_change": float((new[f].mean() - ref[f].mean()) / abs(ref[f].mean())),
                         "train_median": float(ref[f].median()), "batch_median": float(new[f].median()),
                         "median_rel_change": float((new[f].median() - ref[f].median()) / abs(ref[f].median())),
                         "status": "stable" if v < 0.10 else ("moderate" if v < 0.25 else "major")})
    rep = pd.DataFrame(rows); rep.to_csv(os.path.join(a.output_dir, "drift_report.csv"), index=False)
    print("DRIFT_REPORT (reference=train)")
    print(rep[["batch", "feature", "psi", "status", "ks_stat", "ks_pvalue", "mean_rel_change", "median_rel_change", "train_median", "batch_median"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
