#!/usr/bin/env bash
# Upload s3-dist files to S3 as a new version of the neural-pathways data.
#
# Usage:
#     cd browser-data && ./upload_s3_data.sh vN
#
# vN is the next unused version. A published version is never overwritten: deployed builds of
# neural-pathways keep reading the version they were built with, so this refuses a version that
# already holds files.

set -euo pipefail

if [ $# -ne 1 ] || [[ ! "$1" =~ ^v[0-9]+$ ]]; then
  echo "Usage: $0 vN   (the next unused version, e.g. v3)" >&2
  exit 1
fi

BUCKET="models-resources"
PREFIX="neural-pathways/data/$1"
SRC_DIR="$(dirname "$0")/s3-dist"

if [ ! -d "$SRC_DIR" ]; then
  echo "Error: $SRC_DIR not found. Run generate_s3_data.py first." >&2
  exit 1
fi

# `aws s3 ls` exits 1 with no output for a folder that doesn't exist. Anything else, such as an
# expired login (255), means the check couldn't be made, so stop rather than risk overwriting.
status=0
listing="$(aws s3 ls "s3://${BUCKET}/${PREFIX}/")" || status=$?
if [ "$status" -eq 0 ] && [ -n "$listing" ]; then
  echo "Error: s3://${BUCKET}/${PREFIX}/ already exists, and a published version is never overwritten." >&2
  echo "Upload to the next unused version instead." >&2
  exit 1
fi
if [ "$status" -ne 1 ] && [ "$status" -ne 0 ]; then
  echo "Error: couldn't check whether s3://${BUCKET}/${PREFIX}/ exists (aws exited $status)." >&2
  exit 1
fi

aws s3 cp "$SRC_DIR" "s3://${BUCKET}/${PREFIX}/" \
  --recursive \
  --content-type "application/json" \
  --cache-control "max-age=600"
