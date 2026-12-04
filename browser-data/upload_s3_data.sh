#!/usr/bin/env bash
# Upload s3-dist files to S3.
#
# Usage:
#     cd browser-data && ./upload_s3_data.sh

set -euo pipefail

BUCKET="models-resources"
PREFIX="neural-pathways/data/v2"
SRC_DIR="$(dirname "$0")/s3-dist"

if [ ! -d "$SRC_DIR" ]; then
  echo "Error: $SRC_DIR not found. Run generate_s3_data.py first." >&2
  exit 1
fi

aws s3 cp "$SRC_DIR" "s3://${BUCKET}/${PREFIX}/" \
  --recursive \
  --content-type "application/json" \
  --cache-control "max-age=600"
