#!/usr/bin/env bash
# Upload analysis reports to S3.
#
# Usage:
#     cd analysis && ./upload_reports.sh

set -euo pipefail

BUCKET="models-resources"
PREFIX="neural-pathways/analysis/scytacki-1"
SRC_DIR="$(dirname "$0")/reports"

if [ ! -d "$SRC_DIR" ]; then
  echo "Error: $SRC_DIR not found." >&2
  exit 1
fi

echo "Uploading to s3://${BUCKET}/${PREFIX}/"

# HTML files
aws s3 cp "$SRC_DIR" "s3://${BUCKET}/${PREFIX}/" \
  --recursive \
  --exclude "*" \
  --include "*.html" \
  --content-type "text/html" \
  --cache-control "max-age=600"

# JSON files
aws s3 cp "$SRC_DIR" "s3://${BUCKET}/${PREFIX}/" \
  --recursive \
  --exclude "*" \
  --include "*.json" \
  --content-type "application/json" \
  --cache-control "max-age=600"
