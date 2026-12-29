"""Phase 2: launch the training job on ml.m5.large (SKLearn container, script mode) inside a SageMaker Experiments run."""
import json, sys, time
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.inputs import TrainingInput
from sagemaker.experiments.run import Run
from common import load_cfg, sessions, ROOT

cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]
dry = "--dry-run" in sys.argv
from sagemaker import image_uris
CPU_IMAGE = image_uris.retrieve("sklearn", cfg["region"], version="1.2-1", py_version="py3", instance_type="ml.m5.large")  # CPU image, also runs on g5 hosts
est = SKLearn(image_uri=CPU_IMAGE, entry_point="train.py", source_dir=f"{ROOT}/src", framework_version="1.2-1", py_version="py3",
              role=cfg["role_arn"], instance_type=(sys.argv[sys.argv.index("--instance")+1] if "--instance" in sys.argv else cfg["instances"]["training"]), instance_count=1,
              output_path=f"s3://{b}/models/", code_location=f"s3://{b}/code/", sagemaker_session=sm,
              hyperparameters={"seed": cfg["seed"]}, max_run=900, base_job_name="fraud-lgbm",
              disable_profiler=True)
inputs = {k: TrainingInput(f"s3://{b}/data/{k}/", content_type="text/csv") for k in ["train", "validation", "test"]}
print("image:", est.training_image_uri().split("/")[-1], "| instance:", est.instance_type)
if dry: sys.exit(0)
with Run(experiment_name="bank-card-fraud", run_name=f"lgbm-{int(time.time())}", sagemaker_session=sm) as run:
    est.fit(inputs, wait=True, logs="All")
d = sm.sagemaker_client.describe_training_job(TrainingJobName=est.latest_training_job.name)
print("TRAINING_JOB_NAME", d["TrainingJobName"], "| status", d["TrainingJobStatus"])
print("TrainingTimeInSeconds", d.get("TrainingTimeInSeconds"), "| BillableTimeInSeconds", d.get("BillableTimeInSeconds"))
PRICE = {"ml.g5.xlarge": 1.494}.get(est.instance_type)  # USD/hour, AWS Price List API, eu-north-1 training, on-demand
if PRICE and d.get("BillableTimeInSeconds"): print(f"ESTIMATED_COST_USD {PRICE * d['BillableTimeInSeconds'] / 3600:.4f} (price {PRICE}/h x billable seconds)")
print("ModelArtifacts", d["ModelArtifacts"]["S3ModelArtifacts"].replace(b, "<bucket>"))
json.dump({"job": d["TrainingJobName"], "model_data": d["ModelArtifacts"]["S3ModelArtifacts"]}, open(f"{ROOT}/data/training_job.json", "w"))
