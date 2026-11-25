#!/usr/bin/env bash
set -euo pipefail

CLIENT_SLUG="acme-corp"
ENVIRONMENT="prod"
AWS_REGION="us-east-1"
IMAGE_TAG="$(git rev-parse --short HEAD 2>/dev/null || echo 'v0.1.0')"
AI_PROVIDER="bedrock"
AIRGAPPED="true"

usage() {
  cat <<EOF
Usage: $0 [options]
  --client <slug>       Lowercase tenant identifier (default: acme-corp)
  --env <env>           Environment name (default: prod)
  --region <region>     AWS region (default: us-east-1)
  --tag <image_tag>     Immutable container image tag (default: git short SHA)
  --provider <name>     AI provider: bedrock|gemini (default: bedrock)
  --public-alb          Disable airgapped/internal-only ALB for public demo testing
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --client) CLIENT_SLUG="$2"; shift 2 ;;
    --env) ENVIRONMENT="$2"; shift 2 ;;
    --region) AWS_REGION="$2"; shift 2 ;;
    --tag) IMAGE_TAG="$2"; shift 2 ;;
    --provider) AI_PROVIDER="$2"; shift 2 ;;
    --public-alb) AIRGAPPED="false"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown flag: $1"; usage; exit 1 ;;
  esac
done

for cmd in aws docker terraform jq; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Required CLI '$cmd' is not installed." >&2
    exit 1
  fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TF_DIR="${ROOT_DIR}/terraform/environments/client-box"

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
echo "==> Deploying Client-in-a-Box for tenant '${CLIENT_SLUG}' (${ENVIRONMENT}) in ${AWS_REGION} (Account ${AWS_ACCOUNT_ID})"

TF_ARGS=(
  -var="client_slug=${CLIENT_SLUG}"
  -var="environment=${ENVIRONMENT}"
  -var="aws_region=${AWS_REGION}"
  -var="image_tag=${IMAGE_TAG}"
  -var="ai_provider=${AI_PROVIDER}"
  -var="enable_airgapped_mode=${AIRGAPPED}"
  -var="internal_only_alb=${AIRGAPPED}"
)

pushd "${TF_DIR}" >/dev/null
terraform init -input=false

# Stage 1: Provision KMS, S3, and ECR repositories first so images exist before Lambda/ECS deploy
echo "==> Stage 1/3: Provisioning KMS, S3 ingestion bucket, and ECR repositories..."
terraform apply -target=module.storage -input=false -auto-approve "${TF_ARGS[@]}"

API_REPO="$(terraform output -raw ecr_api_repository_url)"
INGEST_REPO="$(terraform output -raw ecr_ingestion_repository_url)"
popd >/dev/null

# Stage 2: Build and push immutable multi-arch/amd64 container images
echo "==> Stage 2/3: Building and pushing API & Ingestion images (${IMAGE_TAG})..."
aws ecr get-login-password --region "${AWS_REGION}" | \
  docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

docker build --platform linux/amd64 -f "${ROOT_DIR}/api/Dockerfile" -t "${API_REPO}:${IMAGE_TAG}" "${ROOT_DIR}"
docker push "${API_REPO}:${IMAGE_TAG}"

docker build --platform linux/amd64 -f "${ROOT_DIR}/ingestion/Dockerfile" -t "${INGEST_REPO}:${IMAGE_TAG}" "${ROOT_DIR}"
docker push "${INGEST_REPO}:${IMAGE_TAG}"

# Stage 3: Full infrastructure deployment (VPC, RDS pgvector, Secrets rotation, EventBridge+Lambda, ECS Fargate)
echo "==> Stage 3/3: Applying full single-tenant VPC stack..."
pushd "${TF_DIR}" >/dev/null
terraform apply -input=false -auto-approve "${TF_ARGS[@]}"

echo ""
echo "=================================================================="
echo " Deployment Complete: ${CLIENT_SLUG}-${ENVIRONMENT}"
echo "=================================================================="
terraform output
popd >/dev/null
