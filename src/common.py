import os, yaml, boto3, sagemaker
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load_cfg():
    ld = lambda f: yaml.safe_load(open(f"{ROOT}/{f}", encoding="utf-8-sig"))
    return {**ld("config.yaml"), **ld("config.local.yaml")}
def sessions(cfg):
    b = boto3.Session(profile_name=cfg["aws_profile"], region_name=cfg["region"])
    return b, sagemaker.Session(boto_session=b, default_bucket=cfg["bucket"])
