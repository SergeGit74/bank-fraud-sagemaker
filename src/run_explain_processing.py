"""Run explain_bias.py as a SageMaker Processing job (SKLearnProcessor, ml.t3.large).
Usage: python run_explain_processing.py [--model-s3 s3://.../model.tar.gz-extracted/model.txt]  (SHAP only if a model is given)"""
import sys, json
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from common import load_cfg, sessions, ROOT
cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]
model_s3 = sys.argv[sys.argv.index("--model-s3") + 1] if "--model-s3" in sys.argv else None
proc = SKLearnProcessor(framework_version="1.2-1", role=cfg["role_arn"], instance_type="ml.t3.large", instance_count=1,
                        sagemaker_session=sm, max_runtime_in_seconds=900, base_job_name="explain-bias")
inputs = [ProcessingInput(source=f"s3://{b}/data/test/test.csv", destination="/opt/ml/processing/input")]
if model_s3: inputs.append(ProcessingInput(source=model_s3, destination="/opt/ml/processing/model"))
proc.run(code="explain_bias.py", inputs=inputs, wait=True, logs=True,
         outputs=[ProcessingOutput(source="/opt/ml/processing/output", destination=f"s3://{b}/explain/output")])
d = sm.sagemaker_client.describe_processing_job(ProcessingJobName=proc.latest_job.name)
secs = (d["ProcessingEndTime"] - d["ProcessingStartTime"]).total_seconds()
print("JOB", d["ProcessingJobName"], d["ProcessingJobStatus"], d["ProcessingResources"]["ClusterConfig"]["InstanceType"])
print(f"PROCESSING_SECONDS (start->end) {secs:.0f}")
sm.download_data(f"{ROOT}/reports", bucket=b, key_prefix="explain/output")
