import pandas as pd
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from common import load_cfg, sessions, ROOT
cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]; sc = sm.sagemaker_client
d = pd.read_csv(f"{ROOT}/data/scored/scored.csv")
top = d[d.flagged == 1].sort_values(["score", "transaction_id"], ascending=[False, True]).head(10)   # ties broken by transaction_id asc
top.to_csv(f"{ROOT}/data/top10.csv", index=False); sm.upload_data(f"{ROOT}/data/top10.csv", bucket=b, key_prefix="explain/top10")
pk = sc.list_model_packages(ModelPackageGroupName=cfg["model_package_group"], ModelApprovalStatus="Approved", SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"][0]
model_url = sc.describe_model_package(ModelPackageName=pk["ModelPackageArn"])["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
proc = SKLearnProcessor(framework_version="1.2-1", role=cfg["role_arn"], instance_type="ml.t3.large", instance_count=1,
                        sagemaker_session=sm, max_runtime_in_seconds=900, base_job_name="shap-top10")
proc.run(code="shap_top10.py", wait=True, logs=True,
         inputs=[ProcessingInput(source=f"s3://{b}/explain/top10/top10.csv", destination="/opt/ml/processing/input"),
                 ProcessingInput(source=model_url, destination="/opt/ml/processing/model")],
         outputs=[ProcessingOutput(source="/opt/ml/processing/output", destination=f"s3://{b}/explain/top10_out")])
d = sc.describe_processing_job(ProcessingJobName=proc.latest_job.name)
print("JOB", d["ProcessingJobName"], d["ProcessingJobStatus"], d["ProcessingResources"]["ClusterConfig"]["InstanceType"])
print(f"PROCESSING_SECONDS (start->end) {(d['ProcessingEndTime'] - d['ProcessingStartTime']).total_seconds():.0f}")
sm.download_data(f"{ROOT}/reports/_tmp_top10", bucket=b, key_prefix="explain/top10_out")
