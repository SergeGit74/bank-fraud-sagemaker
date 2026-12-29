"""Phase 3: register the trained model (Model Registry), approve it, deploy to a SERVERLESS endpoint, invoke 5 samples,
then delete endpoint + endpoint config + model (in `finally`, so nothing is left behind)."""
import io, json, tarfile, time
import boto3, pandas as pd
from sagemaker import image_uris
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.model_metrics import ModelMetrics, MetricsSource
from sagemaker.model import ModelPackage
from sagemaker.serverless import ServerlessInferenceConfig
from common import load_cfg, sessions, ROOT

cfg = load_cfg(); boto_sess, sm = sessions(cfg); b = cfg["bucket"]; GROUP = cfg["model_package_group"]
sc = sm.sagemaker_client; s3 = boto_sess.client("s3"); rt = boto_sess.client("sagemaker-runtime")
job = json.load(open(f"{ROOT}/data/training_job.json")); model_data = job["model_data"]
bkt, key = model_data.replace("s3://", "").split("/", 1)
tf = tarfile.open(fileobj=io.BytesIO(s3.get_object(Bucket=bkt, Key=key)["Body"].read()))
ev = json.load(tf.extractfile("evaluation.json"))
s3.put_object(Bucket=b, Key=f"registry/{job['job']}/evaluation.json", Body=json.dumps(ev).encode())
metrics = ModelMetrics(model_statistics=MetricsSource(s3_uri=f"s3://{b}/registry/{job['job']}/evaluation.json", content_type="application/json"))
try: sc.create_model_package_group(ModelPackageGroupName=GROUP, ModelPackageGroupDescription="LightGBM card-fraud model (synthetic data)")
except sc.exceptions.ClientError as e: print("group exists/err:", e.response["Error"]["Message"][:80])

image = image_uris.retrieve("sklearn", cfg["region"], version="1.2-1", py_version="py3", instance_type="ml.m5.large")
m = SKLearnModel(model_data=model_data, role=cfg["role_arn"], entry_point="train.py", source_dir=f"{ROOT}/src",
                 framework_version="1.2-1", py_version="py3", image_uri=image, sagemaker_session=sm)
pkg = m.register(content_types=["text/csv"], response_types=["text/csv"], inference_instances=["ml.m5.large"],
                 transform_instances=["ml.m5.large"], model_package_group_name=GROUP, model_metrics=metrics,
                 approval_status="PendingManualApproval", description=f"from {job['job']}; threshold {ev['threshold']:.6f}")
arn = pkg.model_package_arn
st = sc.describe_model_package(ModelPackageName=arn)
print("REGISTERED", arn.split("/", 1)[1], "status:", st["ModelApprovalStatus"])
sc.update_model_package(ModelPackageArn=arn, ModelApprovalStatus="Approved", ApprovalDescription="approved after reviewing test metrics")
st = sc.describe_model_package(ModelPackageName=arn)
print("AFTER APPROVAL status:", st["ModelApprovalStatus"], "| metrics attached:", st["ModelMetrics"]["ModelQuality"] if "ModelQuality" in st.get("ModelMetrics", {}) else list(st["ModelMetrics"].keys()))

name = f"fraud-serverless-{int(time.time())}"
try:
    mp = ModelPackage(role=cfg["role_arn"], model_package_arn=arn, sagemaker_session=sm, name=name)
    mp.deploy(initial_instance_count=1, instance_type=None, endpoint_name=name,
              serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2))
    test = pd.read_csv(f"{ROOT}/data/test.csv").sample(5, random_state=cfg["seed"])
    print("ENDPOINT", name, "(serverless)  threshold", ev["threshold"])
    for _, r in test.iterrows():
        body = f"{r.transaction_amount_aed},{int(r.hour_of_day)},{r.amount_zscore_by_holder}"
        t0 = time.time(); resp = rt.invoke_endpoint(EndpointName=name, ContentType="text/csv", Body=body)
        ms = (time.time() - t0) * 1000; score = float(resp["Body"].read().decode())
        print(f"  {r.transaction_id} features=[{body}] label={int(r.label)} score={score:.6f} flagged={score >= ev['threshold']} latency_ms={ms:.0f}")
finally:
    for fn, kw in [(sc.delete_endpoint, {"EndpointName": name}), (sc.delete_endpoint_config, {"EndpointConfigName": name}), (sc.delete_model, {"ModelName": name})]:
        try: fn(**kw); print("deleted", list(kw.values())[0])
        except Exception as e: print("delete note:", str(e)[:100])
    print("endpoints left:", [e["EndpointName"] for e in sc.list_endpoints()["Endpoints"]])
