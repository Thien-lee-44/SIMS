"""Load the built FMU into the BOPTEST object store."""

import argparse
import json
import re
import subprocess
from hashlib import sha256
from pathlib import Path

UPLOAD = """
import hashlib
import json
import os
import sys

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

case_id, checksum = sys.argv[1:]
data = sys.stdin.buffer.read()
if hashlib.sha256(data).hexdigest() != checksum:
    raise ValueError("The received FMU does not match the build result.")
bucket = os.environ["BOPTEST_S3_BUCKET"]
region = os.environ["BOPTEST_REGION"]
client = boto3.client(
    "s3",
    region_name=region,
    endpoint_url=os.environ["BOPTEST_INTERNAL_S3_URL"],
    config=Config(s3={"addressing_style": "path"}),
)
if bucket not in {row["Name"] for row in client.list_buckets()["Buckets"]}:
    client.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
key = f"testcases/ibpsa/{case_id}/{case_id}.fmu"

def require_new_object(request, **_):
    request.headers["If-None-Match"] = "*"

# The released worker SDK needs the precondition set on the signed request.
client.meta.events.register("before-sign.s3.PutObject", require_new_object)
try:
    saved = client.get_object(Bucket=bucket, Key=key)["Body"].read()
except ClientError as error:
    if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
        raise
    try:
        client.put_object(Bucket=bucket, Key=key, Body=data)
    except ClientError as upload_error:
        if upload_error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
            raise
    saved = client.get_object(Bucket=bucket, Key=key)["Body"].read()
if hashlib.sha256(saved).hexdigest() != checksum:
    raise ValueError("Use a different test case name for this FMU.")
print(json.dumps({"testcase": case_id, "fmu_checksum": checksum}))
""".lstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "build", type=Path, help="Directory containing wrapped.fmu and its build result"
    )
    parser.add_argument("testcase", help="Name to select in the BOPTEST API")
    parser.add_argument(
        "--compose",
        type=Path,
        default=Path(__file__).with_name("compose.yaml"),
        help="Compose file for the BOPTEST services",
    )
    parser.add_argument("--project", default="sims-building-simulation", help="Compose project name")
    args = parser.parse_args()
    if re.fullmatch(r"[a-z][a-z0-9_]{0,79}", args.testcase) is None:
        parser.error("Use a lower case test case name with letters, numbers and underscores.")
    try:
        data = (args.build / "wrapped.fmu").read_bytes()
        checksum = sha256(data).hexdigest()
        record = json.loads((args.build / "build_result.json").read_bytes())
        if record["fmu_checksum"] != checksum:
            raise ValueError("The FMU does not match the build result.")
        subprocess.run(
            [
                "docker", "compose", "-f", str(args.compose), "-p", args.project,
                "exec", "-T", "worker", "/miniconda/envs/pyfmi3/bin/python", "-c", UPLOAD,
                args.testcase, checksum,
            ],
            input=data,
            check=True,
        )
    except subprocess.CalledProcessError:
        parser.exit(1, "BOPTEST could not save the FMU.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
