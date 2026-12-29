# Bank card fraud detection on AWS SageMaker and Bedrock

- **Services:** S3, SageMaker (training, Experiments, Model Registry, Serverless Inference, Processing jobs) and Amazon Bedrock (Claude Haiku 4.5).
- **PR-AUC:** 0.862 on SageMaker vs 0.859 in Dataiku (same synthetic test set; threshold rule and split differ, see the comparison below).
- **ROC-AUC:** 0.983 (Dataiku: 0.983).
- **Cost:** about USD 0.10 in total (estimated from list prices and measured job seconds, not an AWS bill).

Rebuild of the LightGBM card-fraud model from the Dataiku project (`bank-fraud-dataiku-project`) on AWS SageMaker, with Amazon Bedrock used for plain-English explanations of flagged transactions. **All data is synthetic.** Region `eu-north-1`. Everything ran from a local machine with the SageMaker Python SDK (v2) and boto3 (profile `sagemaker-lab`); no notebook instance, Studio app or provisioned endpoint was ever started.

## What was built

| Step | What ran | Where |
|---|---|---|
| Data | Generators and feature logic from the Dataiku repo (copied unmodified to `src/dataiku_ref/`), fixed seeds, time-based splits | local, then private S3 bucket |
| Training | LightGBM, class weighting, early stopping, script mode (SKLearn 1.2-1 container) | SageMaker training job, `ml.g5.xlarge` |
| Tracking | Parameters + test metrics logged to SageMaker Experiments (from the launcher) | SageMaker Experiments |
| Registry | Model package group `bank-card-fraud`, test metrics attached, `PendingManualApproval` then `Approved` | SageMaker Model Registry |
| Real-time | Serverless Inference endpoint, 5 `invoke_endpoint` calls, then endpoint, config and model deleted | SageMaker Serverless Inference |
| Batch scoring | Test set scored from the approved registry model | SageMaker **Processing** job, `ml.t3.large` |
| Explainability | Exact TreeSHAP (`pred_contrib`) + Clarify-formula pre-training bias metrics | SageMaker Processing job, `ml.t3.large` |
| Drift | PSI (as in the Dataiku recipe) + KS test + relative change of mean/median, train as reference | SageMaker Processing job, `ml.t3.large` |
| Explanations | One sentence per top-flagged row, with in-code number checks | Amazon Bedrock |

### Things that did NOT go as planned (stated plainly)

- **Batch Transform was replaced by a Processing job** because the account's `ml.m5.large` transform quota is 0 (new account). Scoring ran as a SageMaker Processing job (`score.py`) that loads the approved registry model's `model.tar.gz`. It is not Batch Transform and should not be described as such.
- **Training ran on `ml.g5.xlarge`, not `ml.m5.large`**, because the `ml.m5.large` training quota is 0. Two quota-increase requests (training, processing) were filed and are still `CASE_OPENED`; the transform request could not be filed (the account allows only 2 open requests). The g5 price (USD 1.494/h, AWS Price List API) was checked first; each job billed under 90 seconds. The CPU container image was used on the g5 host.
- **SageMaker Clarify is unavailable**: job creation returned "SageMaker Clarify processing is in maintenance mode and is not available to new customers" (see `src/clarify_bias.py`, kept as evidence). It is replaced by `src/explain_bias.py`: exact TreeSHAP via LightGBM `pred_contrib=True` and bias metrics computed from Clarify's published formulas (my implementation, not Clarify's output). It runs as a SageMaker Processing job.
- **SageMaker is denied by an organisation service control policy in `us-east-1` and `us-west-2`**, so the project uses `eu-north-1`.
- **Bedrock: Claude Haiku 4.5 was initially blocked** ("Model use case details have not been submitted" — Anthropic's use-case form). The first explanation runs used **Amazon Nova Micro** (`eu.amazon.nova-micro-v1:0`, allowed as fallback in the brief). After the use-case form was submitted with `aws bedrock put-use-case-for-model-access`, Haiku 4.5 worked (about 20 minutes later) and produced the final explanations. The script tries Haiku first and falls back to Nova only on that access error.
- **Experiments**: logging from inside the training container failed (no `sagemaker` package there); metrics are logged from the launcher after the job instead.
- No SageMaker Model Monitor schedule was created; drift is computed with a Processing job.

## Architecture

```mermaid
flowchart LR
    G[Dataiku generators + features<br/>seeded, local] --> S3D[(S3 bucket<br/>private, encrypted)]
    S3D --> TR[Training job<br/>LightGBM, script mode]
    TR -->|model.tar.gz| REG[Model Registry<br/>bank-card-fraud]
    TR -.metrics.-> EXP[SageMaker Experiments]
    REG -->|approved| SRV[Serverless endpoint<br/>5 calls, then deleted]
    REG -->|approved model.tar.gz| SC[Processing job<br/>batch scoring]
    S3D --> SC --> SCORED[(scored.csv)]
    REG --> SH[Processing job<br/>TreeSHAP]
    S3D --> BIAS[Processing job<br/>bias metrics]
    S3D --> DR[Processing job<br/>PSI / KS drift]
    SCORED --> TOP[Top-10 flagged rows]
    SH --> TOP --> BR[Bedrock<br/>one-sentence explanation]
    BR --> CHK[Number / driver / sentence checks]
```

## Services and why

- **S3**: private bucket (all public access blocked, AES256 default encryption) for data, models, scored output and reports.
- **SageMaker training (script mode)**: the managed equivalent of Dataiku's visual ML Lab training; `train.py` also holds the inference hooks.
- **SageMaker Experiments**: chosen over managed MLflow because it has no always-on component to price or forget to delete.
- **Model Registry**: versioned, approval-gated model with metrics attached.
- **Serverless Inference**: pay per request; no provisioned endpoint.
- **Processing jobs (`ml.t3.large`)**: scoring, SHAP, bias, drift — the only processing instance type I found with a non-zero quota on this account (`ml.t3.medium`/`large`/`xlarge`).
- **Bedrock**: natural-language explanation of flagged transactions; temperature 0.
- **IAM / Service Quotas / Budgets**: execution role `SageMakerLabExecutionRole` (project-bucket S3 policy, narrow CloudWatch Logs policy, `AmazonSageMakerFullAccess`); an existing USD 10 budget with email alerts.

## How to run

Prerequisites: AWS CLI profile `sagemaker-lab`; `pip install -r requirements.txt` (SDK pinned `<3`); copy `config.local.yaml.example` to `config.local.yaml` (bucket name, role ARN — git-ignored; never commit). Run the SageMaker launchers **from `src/`** (Processing code is passed as a relative path). Set `PYTHONUTF8=1` on Windows.

| Phase | Commands |
|---|---|
| 1 Data | `python src/prepare_data.py` then `python src/upload_data.py` |
| 2 Train | `cd src && python launch_training.py --instance ml.g5.xlarge` (use `ml.m5.large` once the quota is approved) |
| 3 Registry, endpoint, scoring | `python register_and_serve.py` (registers, approves, deploys serverless, invokes 5 times, deletes everything in `finally`); `python run_score_processing.py` |
| 4 Explain + drift | `python run_explain_processing.py --model-s3 s3://<bucket>/explain/model/<job>/model.txt`; `python run_drift_processing.py` |
| 5 Bedrock | `python run_shap_top10.py` then `python explain_flags.py` (`--model <id>` to override) |

Seeds: history 42, train/validation 1042, test 3042, drift batch 5042, shifted drift batch 6042; LightGBM seed 42, `deterministic=True`. Two runs of `prepare_data.py` produced byte-identical CSVs.

## Data and features (same as Dataiku)

Three features per transaction: `transaction_amount_aed`, `hour_of_day`, `amount_zscore_by_holder`. The z-score uses history statistics only (Jan 1–14), all earlier than every labeled row (asserted in code).

| Split | Rows | Fraud | Fraud rate | Window |
|---|---|---|---|---|
| train | 7,000 | 319 | 0.046 | 2026-01-15 → 01-19 |
| validation | 3,000 | 181 | 0.060 | 2026-01-19 → 01-21 |
| test | 10,000 | 500 | 0.050 | 2026-01-22 → 01-28 |
| new_batch (drift, stable) | 10,000 | 500 | 0.050 | 2026-01-29 → 02-04 |
| new_batch_shifted (drift, deliberate shift) | 10,000 | 500 | 0.050 | amounts ×1.30; 30% of rows moved to 00:00–05:59 |

## Measured results

All numbers below were printed by the code that produced them (training job logs, Processing job logs, or recomputed from the downloaded `scored.csv`).

**Test metrics** (10,000 rows, 500 fraud). Threshold rule: top 5% of validation scores.

| Model | PR-AUC | ROC-AUC | Precision | Recall | Alert rate | Threshold |
|---|---|---|---|---|---|---|
| Before z-score fix (`fraud-lgbm-2026-12-29-05-28-39-654`) | 0.858 | 0.983 | 0.917 | 0.756 | 0.041 | 0.698 |
| **After z-score fix** (`fraud-lgbm-2026-12-29-08-11-40-826`, registered as `bank-card-fraud/1`) | 0.862 | 0.983 | 0.902 | 0.756 | 0.042 | 0.852 |

The PR-AUC difference (+0.0035) was not tested for significance. Training: 84 s billed on `ml.g5.xlarge` (earlier run 78 s).

**Drift** (reference = train; `reports/drift_report.csv`):

| Batch | Feature | PSI | Status | KS stat | KS p | Mean rel. change | Median rel. change |
|---|---|---|---|---|---|---|---|
| new_batch | transaction_amount_aed | 0.001 | stable | 0.009 | 0.919 | 0.020 | 0.011 |
| new_batch | hour_of_day | 0.002 | stable | 0.011 | 0.730 | -0.013 | 0.000 |
| new_batch | amount_zscore_by_holder | 0.002 | stable | 0.011 | 0.652 | 0.039 | 0.009 |
| new_batch_shifted | transaction_amount_aed | 0.056 | stable | 0.069 | 0.000 | 0.340 | 0.307 |
| new_batch_shifted | hour_of_day | 0.216 | **moderate** | 0.222 | 0.000 | -0.238 | -0.455 |
| new_batch_shifted | amount_zscore_by_holder | 0.028 | stable | 0.067 | 0.000 | 1.020 | 0.305 |

PSI (10 quantile bins from the reference, as in Dataiku) calls the +30% amount shift "stable"; the KS test and the median change show it clearly.

**Bias** (pre-training, test set, label = fraud; focal group chosen by me): gender == F: CI 0.0096, DPL 0.00024; age ≥ 60: CI 0.4586, DPL 0.000684; nationality == UAE: CI 0.8294, DPL -0.020955, KL 0.003789, JS 0.000999 (6.9% vs 4.8% fraud rate; 853 focal rows, not tested for significance).

**SHAP** (2,000 test rows, mean |SHAP|, log-odds): hour_of_day 1.351321, transaction_amount_aed 0.479067, amount_zscore_by_holder 0.279132.

**Serverless endpoint**: 5 invocations, scores 0.001875–0.571766; latency 177–191 ms warm, 964 ms and 2,178 ms for the first two calls (cold start). Endpoint, config and model deleted afterwards.

**Bedrock explanations** (top 10 flagged rows, `reports/flag_explanations.csv`). The top 10 are an arbitrary selection: 251 of the 419 flagged rows tie at the maximum score 0.961585; ties were broken by transaction ID. The model sees only the top-2 drivers and their values (no SHAP numbers, no score, no label); temperature 0. Checks in code: (a) every number matches an input (separators and rounding allowed), (b) both top drivers mentioned, (c) exactly one sentence.

| Run | Model | Prompt | Checks passed (all of a, b, c) | Tokens in / out | Est. cost |
|---|---|---|---|---|---|
| `flag_explanations_v1_nova.csv` | Nova Micro | first (numbers-only check) | 10/10 numbers-only; sentences mediocre ("SHAP +3.733" fragments) | 2,400 / 405 | ~USD 0.00014 (assumed, unverified price) |
| `flag_explanations_v2_nova.csv` | Nova Micro | investigator prompt | **2/10** (8 failed "both drivers": z-score not phrased as standard deviations); a, c 10/10 | 2,230 / 422 | ~USD 0.00014 (assumed, unverified price) |
| `flag_explanations.csv` | **Claude Haiku 4.5** (`eu.anthropic.claude-haiku-4-5-20251001-v1:0`) | investigator prompt | **10/10** | 2,340 / 421 | ~USD 0.0044 (Anthropic list price USD 1/5 per MTok; Bedrock EU price may differ) |

Example (EVH000146). Nova: "The transaction was flagged due to a 67,462.06 AED amount and a z-score of 18.820 above this cardholder's usual spending." Haiku: "This transaction for 67,462.06 AED is about 18.8 standard deviations above this cardholder's usual spending." The checks verify numbers and structure, not meaning or tone: Haiku's wording is better, but several sentences fuse the two drivers (amount and amount-vs-usual) into one phrase, and the last five read slightly awkwardly ("combined with spending that is about 14.5 standard deviations above…"). Hour was never a top-2 driver in these 10 rows, so the clock-time rule was not exercised.

## Dataiku vs SageMaker

Dataiku figures are **from my Dataiku project summary (23 December 2026)**; project: [bank-fraud-dataiku-project](https://github.com/SergeGit74/bank-fraud-dataiku-project). SageMaker figures are measured on the same 10,000 test rows (seed 3042; only dates shifted a week later, so the features are unchanged) and recomputed from `scored.csv`.

| | Dataiku | SageMaker |
|---|---|---|
| Threshold | 0.95 | 0.852 |
| Flagged | 383 | 419 |
| Precision | 0.958 | 0.902 |
| Recall | 0.734 | 0.756 |
| F1 | 0.831 | 0.823 |
| PR-AUC | 0.859 | 0.862 |
| ROC-AUC | 0.983 | 0.983 |
| Caught: amount_spike | 174/180 | 176/180 |
| Caught: spike_at_night | 97/100 | 100/100 |
| Caught: card_testing_burst | 94/100 | 100/100 |
| Caught: night_owl | 2/120 | 2/120 |
| Rows excluded | 24 `no_history` | none |

Differences that make the comparison imperfect:
1. **Threshold rule**: Dataiku uses a fixed 0.95; SageMaker flags the top 5% of validation scores (alert-capacity rule), giving 0.852 and 419 alerts. Precision/recall are not directly comparable at different operating points.
2. **Time split of the tune set**: here the Dataiku tune set (seed 1042) is split 70/30 by time into train/validation, and test is shifted a week later; Dataiku's LightGBM used a random 80/20 split of the tune set (`ssdSplitMode: RANDOM`).
3. **`no_history` rows**: Dataiku excluded 24 rows; here they are scored using the global-std fallback described below.
4. **z-score denominator** (deliberate deviation, Dataiku repo untouched): Dataiku divides by `std + 1e-6`, giving z-scores up to ~1.2e10 for holders with std 0. Here, if a holder's history std is 0 or the holder has fewer than 3 history transactions, the global std of all history amounts (3,021.88) is used (0.37–0.53% of rows per split).

Mapping: Dataiku visual ML Lab → training job; saved model / MLflow registry → Model Registry; scoring recipe / scenario → Processing job (Batch Transform not available, see above); `compute_drift_report.py` → `drift_report.py` (PSI kept as is, KS and relative changes added); Dataiku data quality rule on drift → not rebuilt.

## Limitations

- Synthetic data, 10k-row evaluation sets, a 3-feature model: results illustrate the pipeline, not real fraud performance. Single run per configuration; no confidence intervals.
- `night_owl` fraud (ordinary amounts at night) is essentially undetectable with these features (2/120), as in Dataiku. `card_testing_burst` is caught fully here because its tiny amounts give very negative z-scores; I did not check why Dataiku's LightGBM catches only 94/100.
- Validation fraud rate (6.0%) differs from test (5.0%), so the alert rate on test (4.19%) is below the 5% capacity target.
- SHAP was computed on a 2,000-row sample; bias metrics use my implementation of Clarify's formulas on focal groups I chose.
- Batch scoring ran as a Processing job, not Batch Transform; training ran on a GPU-family instance; Clarify was not used (see above).
- Explanation checks verify numbers and structure only; the Nova Micro cost figures use an assumed, unverified list price.

## AWS cost

Estimated from list prices and measured job seconds (not an AWS bill; Cost Explorer was not queried): training 162 s on `ml.g5.xlarge` at USD 1.494/h ≈ USD 0.067; six Processing jobs, 917 s on `ml.t3.large` at USD 0.104/h ≈ USD 0.027; serverless endpoint, S3, Bedrock (about 2,700 tokens per run; Haiku run ≈ USD 0.0044) each under a cent. **Total ≈ USD 0.10 against the USD 10 budget.** Check the Billing console for the actual figure before quoting it.

S3 storage: about 6.4 MB (30 objects) ≈ USD 0.00015/month at an assumed ~USD 0.023/GB-month (S3 Standard; not verified). The bucket was left in place.

## Files

`src/prepare_data.py`, `upload_data.py`, `train.py`, `launch_training.py`, `register_and_serve.py`, `score.py`, `run_score_processing.py`, `explain_bias.py`, `run_explain_processing.py`, `clarify_bias.py` (evidence of failed attempt), `drift_report.py`, `run_drift_processing.py`, `shap_top10.py`, `run_shap_top10.py`, `explain_flags.py`, `common.py`, `dataiku_ref/` (unmodified copies from the Dataiku repo). Reports in `reports/`. Data is git-ignored; credentials, account ID, bucket name and role ARN live only in `config.local.yaml`.
