"""Run score.py as a Processing job on ml.t3.large; model.tar.gz URL is read from the APPROVED registry package."""
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from common import load_cfg, sessions, ROOT
cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]; sc = sm.sagemaker_client
pk = sc.list_model_packages(ModelPackageGroupName=cfg["model_package_group"], ModelApprovalStatus="Approved", SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"][0]
det = sc.describe_model_package(ModelPackageName=pk["ModelPackageArn"])
model_url = det["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
print("REGISTRY PACKAGE", pk["ModelPackageArn"].split("/", 1)[1], det["ModelApprovalStatus"], "| model:", model_url.replace(b, "<bucket>"))
proc = SKLearnProcessor(framework_version="1.2-1", role=cfg["role_arn"], instance_type="ml.t3.large", instance_count=1,
                        sagemaker_session=sm, max_runtime_in_seconds=900, base_job_name="score-test")
proc.run(code="score.py", wait=True, logs=True,
         inputs=[ProcessingInput(source=f"s3://{b}/data/test/test.csv", destination="/opt/ml/processing/input"),
                 ProcessingInput(source=model_url, destination="/opt/ml/processing/model")],
         outputs=[ProcessingOutput(source="/opt/ml/processing/output", destination=f"s3://{b}/scored/test")])
d = sc.describe_processing_job(ProcessingJobName=proc.latest_job.name)
print("JOB", d["ProcessingJobName"], d["ProcessingJobStatus"], d["ProcessingResources"]["ClusterConfig"]["InstanceType"])
print(f"PROCESSING_SECONDS (start->end) {(d['ProcessingEndTime'] - d['ProcessingStartTime']).total_seconds():.0f}")
sm.download_data(f"{ROOT}/data/scored", bucket=b, key_prefix="scored/test")
