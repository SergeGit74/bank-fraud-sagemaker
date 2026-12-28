"""Phase 1: create the private S3 bucket (idempotent) and upload the CSV splits."""
import os, yaml, boto3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = {**yaml.safe_load(open(f"{ROOT}/config.yaml", encoding="utf-8-sig")), **yaml.safe_load(open(f"{ROOT}/config.local.yaml", encoding="utf-8-sig"))}
sess = boto3.Session(profile_name=cfg["aws_profile"], region_name=cfg["region"])
s3, bucket = sess.client("s3"), cfg["bucket"]
if bucket not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
    s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": cfg["region"]})
    print("created bucket")
s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration=dict(
    BlockPublicAcls=True, IgnorePublicAcls=True, BlockPublicPolicy=True, RestrictPublicBuckets=True))
s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration={"Rules": [
    {"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
for n in ["train", "validation", "test", "new_batch", "new_batch_shifted"]:
    s3.upload_file(f"{ROOT}/data/{n}.csv", bucket, f"data/{n}/{n}.csv")
# verify
print("public access block:", s3.get_public_access_block(Bucket=bucket)["PublicAccessBlockConfiguration"])
print("encryption:", s3.get_bucket_encryption(Bucket=bucket)["ServerSideEncryptionConfiguration"]["Rules"][0]["ApplyServerSideEncryptionByDefault"])
for o in s3.list_objects_v2(Bucket=bucket)["Contents"]:
    print(f"  s3://<bucket>/{o['Key']}  {o['Size']:,} bytes")
