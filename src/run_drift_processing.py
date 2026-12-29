"""Run drift_report.py as a SageMaker Processing job (SKLearnProcessor, ml.t3.large)."""
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from common import load_cfg, sessions, ROOT
cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]
proc = SKLearnProcessor(framework_version="1.2-1", role=cfg["role_arn"], instance_type="ml.t3.large", instance_count=1,
                        sagemaker_session=sm, max_runtime_in_seconds=900, base_job_name="drift-psi")
ins = [ProcessingInput(source=f"s3://{b}/data/{n}/{n}.csv", destination=f"/opt/ml/processing/input/{n}") for n in ["train", "new_batch", "new_batch_shifted"]]
proc.run(code="drift_report.py", inputs=ins, wait=True, logs=True,
         outputs=[ProcessingOutput(source="/opt/ml/processing/output", destination=f"s3://{b}/drift/output")])
d = sm.sagemaker_client.describe_processing_job(ProcessingJobName=proc.latest_job.name)
print("JOB", d["ProcessingJobName"], d["ProcessingJobStatus"], d["ProcessingResources"]["ClusterConfig"]["InstanceType"])
print(f"PROCESSING_SECONDS (start->end) {(d['ProcessingEndTime'] - d['ProcessingStartTime']).total_seconds():.0f}")
sm.download_data(f"{ROOT}/reports", bucket=b, key_prefix="drift/output")
