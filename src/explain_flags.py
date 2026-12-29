"""Phase 5: one-sentence Bedrock explanations for the top-10 flagged rows, with an in-code number check.
Model sees ONLY: the 3 feature values, the model score, and the top-2 SHAP drivers (by |SHAP|). No labels, no ids, no threshold."""
import re, sys, pandas as pd, boto3
from common import load_cfg, ROOT
cfg = load_cfg(); MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else cfg["bedrock"]["model_id"]
PRICES = {"haiku": (1.0, 5.0, "Anthropic list price, Haiku 4.5"), "nova-micro": (0.035, 0.14, "ASSUMED Nova Micro list price, NOT verified")}  # USD per MTok
PRICE_IN, PRICE_OUT, PRICE_NOTE = [(*v[:2], v[2]) for k, v in PRICES.items() if k in MODEL][0]; PRICE_IN, PRICE_OUT = PRICE_IN / 1e6, PRICE_OUT / 1e6
sh = pd.read_csv(f"{ROOT}/reports/shap_top10.csv"); meta = pd.read_csv(f"{ROOT}/data/top10.csv")[["transaction_id", "label", "fraud_pattern"]]
sh = sh.merge(meta, on="transaction_id")
F = {"transaction_amount_aed": "transaction amount (AED)", "hour_of_day": "hour of day", "amount_zscore_by_holder": "amount z-score vs the cardholder's own history"}
SYSTEM = ("You explain, in plain English, why a card transaction was flagged by a fraud model. Write exactly ONE sentence. "
          "Use ONLY the numbers given in the data block, copied exactly as written (do not round, convert, or combine them). "
          "Do not compute any new number (no percentages, ratios, differences or multiples). Do not state or guess anything not in the data "
          "(no merchant, place, customer, or fraud type). SHAP values are in log-odds units: positive pushes the score toward fraud. Output only the sentence.")
NUM = re.compile(r"\d[\d,]*\.?\d*|\.\d+")
def nums(text): return [float(x.replace(",", "").rstrip(".")) for x in NUM.findall(text)]

def build(r):
    drivers = sorted(F, key=lambda f: -abs(r[f"shap_{f}"]))[:2]
    fmt = {"transaction_amount_aed": f"{r.transaction_amount_aed:.2f}", "hour_of_day": f"{int(r.hour_of_day)}", "amount_zscore_by_holder": f"{r.amount_zscore_by_holder:.3f}"}
    lines = ["Features:"] + [f"- {F[f]}: {fmt[f]}" for f in F] + [f"Model fraud score (0 to 1): {r.model_score:.4f}", "Top SHAP drivers (largest effect first):"]
    lines += [f"- {F[f]} = {fmt[f]}, SHAP {r[f'shap_{f}']:+.3f}" for f in drivers]
    return "\n".join(lines)

bd = boto3.Session(profile_name=cfg["aws_profile"], region_name=cfg["region"]).client("bedrock-runtime")
rows, tin, tout = [], 0, 0
for _, r in sh.iterrows():
    data = build(r)
    resp = bd.converse(modelId=MODEL, system=[{"text": SYSTEM}], messages=[{"role": "user", "content": [{"text": data}]}],
                       inferenceConfig={"temperature": 0, "maxTokens": 150})
    sent = resp["output"]["message"]["content"][0]["text"].strip(); u = resp["usage"]; tin += u["inputTokens"]; tout += u["outputTokens"]
    allowed = {abs(x) for x in nums(data)}; used = nums(sent)
    bad = [x for x in used if abs(x) not in allowed]
    n_sent = len([s for s in re.split(r"(?<=[.!?])\s+", sent) if s])
    ok = (not bad) and n_sent == 1
    rows.append({"transaction_id": r.transaction_id, "input": data.replace("\n", " | "), "sentence": sent, "numbers_in_sentence": used,
                 "numbers_not_in_input": bad, "n_sentences": n_sent, "check": "PASS" if ok else "FAIL",
                 "input_tokens": u["inputTokens"], "output_tokens": u["outputTokens"], "true_label": r.label, "true_pattern": r.fraud_pattern})
out = pd.DataFrame(rows); out.to_csv(f"{ROOT}/reports/flag_explanations.csv", index=False)
for i, r in out.iterrows():
    print(f"{i+1:>2}. [{r.check}] {r.transaction_id}: {r.sentence}" + (f"   <-- numbers not in input: {r.numbers_not_in_input}" if r.numbers_not_in_input else "") + (f"   <-- {r.n_sentences} sentences" if r.n_sentences != 1 else ""))
print(f"CHECK_SUMMARY pass={int((out.check=='PASS').sum())} fail={int((out.check=='FAIL').sum())}")
print(f"TOKENS input={tin} output={tout} | model={MODEL} | ESTIMATED_COST_USD {tin*PRICE_IN + tout*PRICE_OUT:.6f} ({PRICE_NOTE}; Bedrock EU price may differ)")
