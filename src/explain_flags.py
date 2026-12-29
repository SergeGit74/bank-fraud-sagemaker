"""Phase 5 (v2): one-sentence Bedrock explanation per top-10 flagged row, for a fraud investigator.
The model sees ONLY the top-2 SHAP drivers (by |SHAP|, largest first) with their values - no SHAP numbers, no score, no label.
Checks in code: (a) every number in the sentence matches an input number (thousands separators and rounding to fewer decimals allowed;
clock times must equal the input hour as HH:00), (b) both top drivers are mentioned (by value), (c) exactly one sentence.
Model: tries Haiku 4.5 (cfg) first; falls back to Nova Micro ONLY if Haiku returns the use-case/access error. The model that ran is recorded."""
import re, sys, pandas as pd, boto3
from botocore.exceptions import ClientError
from common import load_cfg, ROOT
cfg = load_cfg()
PRIMARY, FALLBACK = "eu.anthropic.claude-haiku-4-5-20251001-v1:0", "eu.amazon.nova-micro-v1:0"
PRICES = {"haiku": (1.0, 5.0, "Anthropic list price, Haiku 4.5"), "nova-micro": (0.035, 0.14, "ASSUMED Nova Micro list price, NOT verified")}  # USD per MTok
sh = pd.read_csv(f"{ROOT}/reports/shap_top10.csv").merge(pd.read_csv(f"{ROOT}/data/top10.csv")[["transaction_id", "label", "fraud_pattern"]], on="transaction_id")
NAMES = {"transaction_amount_aed": "transaction amount", "hour_of_day": "hour of day", "amount_zscore_by_holder": "amount relative to this cardholder's usual spending"}
SYSTEM = ("You write ONE sentence for a fraud investigator, in plain business language, explaining why a card transaction was flagged. "
          "You are given the two main drivers, largest first. Mention BOTH drivers by name and value, in that order. Formatting rules: "
          "show the amount in AED with thousands separators (e.g. 46,963.34 AED); express the z-score as \"about N standard deviations above this "
          "cardholder's usual spending\" (round N to one decimal); give the hour as a 24-hour clock time written HH:00 (e.g. 02:00). "
          "Use ONLY the numbers given; do not compute any other number; do not mention the model, SHAP, scores or probabilities; do not mention "
          "merchants, places, customers or fraud types. Output only the sentence.")

def drivers(r): return sorted(NAMES, key=lambda f: -abs(r[f"shap_{f}"]))[:2]
def val_text(f, r): return {"transaction_amount_aed": f"{r.transaction_amount_aed:.2f} AED", "hour_of_day": f"hour {int(r.hour_of_day)} (24-hour clock)", "amount_zscore_by_holder": f"z-score {r.amount_zscore_by_holder:.3f}"}[f]
def build(r): return "Main drivers (largest first), both raised the fraud risk:\n" + "\n".join(f"{i+1}. {NAMES[f]}: {val_text(f, r)}" for i, f in enumerate(drivers(r)))

NUM = re.compile(r"\d[\d,]*\.?\d*|\.\d+"); CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b")
def num(s): return float(s.replace(",", "").rstrip("."))
def decimals(s): s = s.replace(",", "").rstrip("."); return len(s.split(".")[1]) if "." in s else 0
def matches(s, inputs):  # exact, or equal to an input rounded to the sentence number's own decimals
    v, d = num(s), decimals(s); return any(abs(v - x) < 1e-9 or abs(v - round(x, d)) < 1e-9 for x in inputs)

def check(sent, r):
    ins = [r.transaction_amount_aed, r.amount_zscore_by_holder, float(r.hour_of_day)]
    clocks = CLOCK.findall(sent); rest = CLOCK.sub(" ", sent)
    bad = [x for x in NUM.findall(rest) if not matches(x, ins)] + [f"{h}:{m}" for h, m in clocks if not (int(h) == int(r.hour_of_day) and m == "00")]
    nums_in = NUM.findall(rest)
    found = {"transaction_amount_aed": any(matches(x, [r.transaction_amount_aed]) and decimals(x) >= 2 for x in nums_in) ,
             "amount_zscore_by_holder": any(matches(x, [r.amount_zscore_by_holder]) for x in nums_in) and "standard deviation" in sent.lower(),
             "hour_of_day": any(int(h) == int(r.hour_of_day) and m == "00" for h, m in clocks)}
    miss = [f for f in drivers(r) if not found[f]]
    n_sent = len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", sent.strip()) if s])
    a, b, c = (not bad), (not miss), n_sent == 1
    return {"a_numbers": "PASS" if a else "FAIL", "b_both_drivers": "PASS" if b else "FAIL", "c_one_sentence": "PASS" if c else "FAIL",
            "numbers_not_in_input": bad, "drivers_missing": miss, "check": "PASS" if (a and b and c) else "FAIL"}

bd = boto3.Session(profile_name=cfg["aws_profile"], region_name=cfg["region"]).client("bedrock-runtime")
def call(model, data):
    return bd.converse(modelId=model, system=[{"text": SYSTEM}], messages=[{"role": "user", "content": [{"text": data}]}], inferenceConfig={"temperature": 0, "maxTokens": 200})
model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else PRIMARY
try: call(model, "ping")
except ClientError as e:
    if model == PRIMARY and e.response["Error"]["Code"] in ("ResourceNotFoundException", "AccessDeniedException"):
        print(f"FALLBACK: {model} blocked ({e.response['Error']['Code']}); using {FALLBACK}"); model = FALLBACK
    else: raise
print("MODEL RAN:", model)
pin, pout, note = [v for k, v in PRICES.items() if k in model][0]
rows, tin, tout = [], 0, 0
for _, r in sh.iterrows():
    data = build(r); resp = call(model, data); u = resp["usage"]; tin += u["inputTokens"]; tout += u["outputTokens"]
    sent = resp["output"]["message"]["content"][0]["text"].strip()
    rows.append({"transaction_id": r.transaction_id, "model": model, "input": data.replace("\n", " | "), "sentence": sent, **check(sent, r),
                 "input_tokens": u["inputTokens"], "output_tokens": u["outputTokens"], "true_label": r.label, "true_pattern": r.fraud_pattern})
out = pd.DataFrame(rows); out.to_csv(f"{ROOT}/reports/flag_explanations.csv", index=False)
old = pd.read_csv(f"{ROOT}/reports/flag_explanations_v2_nova.csv").set_index("transaction_id").sentence
for i, r in out.iterrows():
    print(f"\n{i+1:>2}. {r.transaction_id}  checks: a={r.a_numbers} b={r.b_both_drivers} c={r.c_one_sentence} => {r.check}")
    print(f"    NOVA : {old[r.transaction_id]}\n    {model.split('.')[-1][:12].upper():<5}: {r.sentence}")
    if r.numbers_not_in_input or r.drivers_missing: print(f"    ! numbers not in input: {r.numbers_not_in_input} | drivers missing: {r.drivers_missing}")
print(f"\nCHECK_SUMMARY pass={int((out.check=='PASS').sum())} fail={int((out.check=='FAIL').sum())}  (a={int((out.a_numbers=='PASS').sum())} b={int((out.b_both_drivers=='PASS').sum())} c={int((out.c_one_sentence=='PASS').sum())} of 10)")
print(f"TOKENS input={tin} output={tout} | model={model} | ESTIMATED_COST_USD {(tin*pin + tout*pout)/1e6:.6f} ({note}; Bedrock EU price may differ)")
