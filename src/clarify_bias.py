"""EVIDENCE OF ATTEMPT - does not run on this account.
CreateProcessingJob returned ValidationException: "SageMaker Clarify processing is in maintenance mode and is not
available to new customers." Replaced by src/explain_bias.py (local TreeSHAP + Clarify-formula bias metrics).

Phase 4a: SageMaker Clarify PRE-TRAINING bias analysis (data only, no model, no endpoint) on ml.t3.large."""
import json, sys, time, pandas as pd
from sagemaker import clarify
from common import load_cfg, sessions, ROOT

INSTANCE = "ml.t3.large"
cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]
cols = ["label", "transaction_amount_aed", "hour_of_day", "amount_zscore_by_holder", "gender", "age", "nationality"]
pd.read_csv(f"{ROOT}/data/test.csv")[cols].to_csv(f"{ROOT}/data/clarify_bias_input.csv", index=False)
sm.upload_data(f"{ROOT}/data/clarify_bias_input.csv", bucket=b, key_prefix="clarify/input")
out = f"s3://{b}/clarify/bias_output"
proc = clarify.SageMakerClarifyProcessor(role=cfg["role_arn"], instance_count=1, instance_type=INSTANCE,
                                         sagemaker_session=sm, max_runtime_in_seconds=900)
data_cfg = clarify.DataConfig(s3_data_input_path=f"s3://{b}/clarify/input/clarify_bias_input.csv", s3_output_path=out,
                              label="label", headers=cols, dataset_type="text/csv")
bias_cfg = clarify.BiasConfig(label_values_or_threshold=[1],
                              facet_name=["gender", "age", "nationality"],
                              facet_values_or_threshold=[["F"], [60], ["UAE"]])
proc.run_pre_training_bias(data_config=data_cfg, data_bias_config=bias_cfg, methods="all", wait=True, logs=False)
job = proc.latest_job.name
d = sm.sagemaker_client.describe_processing_job(ProcessingJobName=job)
secs = (d["ProcessingEndTime"] - d["ProcessingStartTime"]).total_seconds()
print("JOB", job, d["ProcessingJobStatus"], "| instance", d["ProcessingResources"]["ClusterConfig"]["InstanceType"])
print(f"start->end seconds: {secs:.0f}  (billing is per-second on this window; no separate billable field on processing jobs)")
s3 = boto_sess.client("s3")
rep = json.loads(s3.get_object(Bucket=b, Key=f"clarify/bias_output/analysis.json")["Body"].read())
json.dump(rep, open(f"{ROOT}/reports/clarify_pretraining_bias.json", "w"), indent=1)
print("analysis.json keys:", list(rep.keys()))
