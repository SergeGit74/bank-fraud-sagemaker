"""SageMaker script-mode entry point (SKLearn container): LightGBM fraud model.

Training: class weighting (scale_pos_weight = neg/pos on train), early stopping on the validation set (PR-AUC).
Threshold rule (chosen on VALIDATION only): flag the top ALERT_CAPACITY (5%) of transactions by score,
i.e. threshold = the (1 - ALERT_CAPACITY) quantile of validation scores. Applied unchanged to test.
Test metrics: PR-AUC, ROC-AUC, precision, recall, alert rate, plus recall per fraud pattern.
Also provides model_fn/input_fn/predict_fn/output_fn so the same file serves inference (batch transform / endpoint).
"""
import argparse, json, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = ["transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder"]  # same 3 as Dataiku
ALERT_CAPACITY = 0.05


def metrics_at(y, score, thr, patterns=None):
    flag = score >= thr
    tp = int((flag & (y == 1)).sum())
    out = {"pr_auc": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score)),
           "precision": tp / max(int(flag.sum()), 1), "recall": tp / max(int((y == 1).sum()), 1),
           "alert_rate": float(flag.mean()), "n": int(len(y)), "n_fraud": int(y.sum()), "n_alerts": int(flag.sum())}
    if patterns is not None:
        out["recall_by_pattern"] = {p: {"fraud_rows": int(((patterns == p) & (y == 1)).sum()),
                                        "caught": int(((patterns == p) & flag).sum()),
                                        "recall": float(((patterns == p) & flag).sum() / max(((patterns == p) & (y == 1)).sum(), 1))}
                                    for p in sorted(set(patterns[y == 1]))}
    return out


def log_to_experiments(params, metrics):
    """Log to SageMaker Experiments if the job was launched inside a Run; no-op locally."""
    try:
        from sagemaker.experiments import load_run
        with load_run() as run:
            for k, v in params.items(): run.log_parameter(k, v)
            for k, v in metrics.items(): run.log_metric(name=k, value=v)
        print("logged to SageMaker Experiments")
    except Exception as e:
        print(f"(Experiments logging skipped: {type(e).__name__})")


def train(args):
    tr = pd.read_csv(os.path.join(args.train, "train.csv"))
    va = pd.read_csv(os.path.join(args.validation, "validation.csv"))
    te = pd.read_csv(os.path.join(args.test, "test.csv"))
    pos, neg = int(tr.label.sum()), int((tr.label == 0).sum())
    params = {"objective": "binary", "metric": "average_precision", "learning_rate": args.learning_rate,
              "num_leaves": args.num_leaves, "min_child_samples": args.min_child_samples,
              "feature_fraction": 1.0, "scale_pos_weight": neg / pos, "seed": args.seed,
              "deterministic": True, "force_row_wise": True, "verbose": -1, "num_threads": 2}
    dtr = lgb.Dataset(tr[FEATURES], tr.label); dva = lgb.Dataset(va[FEATURES], va.label, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=args.num_boost_round, valid_sets=[dva], valid_names=["validation"],
                        callbacks=[lgb.early_stopping(args.early_stopping_rounds), lgb.log_evaluation(25)])
    best = booster.best_iteration
    s_va, s_te = booster.predict(va[FEATURES], num_iteration=best), booster.predict(te[FEATURES], num_iteration=best)
    thr = float(np.quantile(s_va, 1 - ALERT_CAPACITY))
    result = {"threshold": thr, "threshold_rule": f"top {ALERT_CAPACITY:.0%} of validation scores",
              "best_iteration": int(best), "scale_pos_weight": neg / pos, "features": FEATURES,
              "validation": metrics_at(va.label.values, s_va, thr, va.fraud_pattern.values),
              "test": metrics_at(te.label.values, s_te, thr, te.fraud_pattern.values)}
    os.makedirs(args.model_dir, exist_ok=True)
    booster.save_model(os.path.join(args.model_dir, "model.txt"))
    json.dump(result, open(os.path.join(args.model_dir, "evaluation.json"), "w"), indent=2)
    t = result["test"]
    print("METRICS " + json.dumps({k: t[k] for k in ["pr_auc", "roc_auc", "precision", "recall", "alert_rate"]}))
    print("THRESHOLD", thr, "BEST_ITERATION", best)
    print("RECALL_BY_PATTERN " + json.dumps(t["recall_by_pattern"]))
    log_to_experiments({**{k: v for k, v in params.items() if k != "verbose"}, "alert_capacity": ALERT_CAPACITY, "threshold": thr},
                       {f"test_{k}": t[k] for k in ["pr_auc", "roc_auc", "precision", "recall", "alert_rate"]} |
                       {f"val_{k}": result["validation"][k] for k in ["pr_auc", "roc_auc", "precision", "recall"]})


# ---- inference hooks (SKLearn container) ----
def model_fn(model_dir):
    return lgb.Booster(model_file=os.path.join(model_dir, "model.txt"))

def input_fn(body, content_type="text/csv"):
    if content_type != "text/csv": raise ValueError(f"unsupported content type {content_type}")
    text = body.decode() if isinstance(body, bytes) else body
    rows = [[float(x) for x in ln.split(",")] for ln in text.strip().splitlines() if ln.strip()]
    return pd.DataFrame(rows, columns=FEATURES)

def predict_fn(df, model):
    return model.predict(df)

def output_fn(pred, accept="text/csv"):
    return "\n".join(f"{p:.8f}" for p in pred), "text/csv"


if __name__ == "__main__":
    e = os.environ.get
    ap = argparse.ArgumentParser()
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--num-leaves", type=int, default=31)
    ap.add_argument("--min-child-samples", type=int, default=20)
    ap.add_argument("--num-boost-round", type=int, default=1000)
    ap.add_argument("--early-stopping-rounds", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-dir", default=e("SM_MODEL_DIR", "model_artifacts"))
    ap.add_argument("--train", default=e("SM_CHANNEL_TRAIN", "data/train"))
    ap.add_argument("--validation", default=e("SM_CHANNEL_VALIDATION", "data/validation"))
    ap.add_argument("--test", default=e("SM_CHANNEL_TEST", "data/test"))
    train(ap.parse_args())
