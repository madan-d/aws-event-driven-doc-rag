#!/usr/bin/env bash
set -euo pipefail

CLIENT_SLUG="${1:-acme-corp}"
ENVIRONMENT="${2:-prod}"
AWS_REGION="${3:-us-east-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TF_DIR="${ROOT_DIR}/terraform/environments/client-box"

pushd "${TF_DIR}" >/dev/null

BUCKET_NAME="$(terraform output -raw s3_ingestion_bucket 2>/dev/null || true)"
if [[ -n "${BUCKET_NAME}" ]]; then
  echo "==> Emptying versioned objects in s3://${BUCKET_NAME}..."
  aws s3api list-object-versions --bucket "${BUCKET_NAME}" --region "${AWS_REGION}" \
    --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' --output json | \
    jq -c 'select(.Objects != null)' | \
    xargs -r -I{} aws s3api delete-objects --bucket "${BUCKET_NAME}" --region "${AWS_REGION}" --delete '{}' >/dev/null || true
fi

echo "==> Destroying Terraform resources for ${CLIENT_SLUG}-${ENVIRONMENT}..."
terraform destroy \
  -var="client_slug=${CLIENT_SLUG}" \
  -var="environment=${ENVIRONMENT}" \
  -var="aws_region=${AWS_REGION}" \
  -var="force_destroy_bucket=true" \
  -auto-approve

popd >/dev/null
echo "==> Teardown complete."
