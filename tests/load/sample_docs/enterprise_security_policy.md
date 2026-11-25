# Enterprise Client-in-a-Box Security & Data Residency Policy

## 1. Network Isolation & Zero Data Egress
All customer documents ingested into Amazon S3 remain inside the tenant's isolated AWS VPC (`10.42.0.0/16`).
In air-gapped mode, the VPC omits Internet Gateways and NAT Gateways; compute tiers communicate exclusively through AWS PrivateLink Interface Endpoints (`secretsmanager`, `bedrock-runtime`, `ecr.api`, `ecr.dkr`, `logs`, `sqs`) and the S3 Gateway Endpoint.

## 2. Encryption & Automated Secret Rotation
- S3 buckets enforce TLS 1.2+ (`aws:SecureTransport`) and SSE-KMS with customer-managed CMKs.
- RDS PostgreSQL with `pgvector` runs inside isolated database subnets (`publicly_accessible = false`) with automated AWS-managed master secret rotation.
- Application API credentials in AWS Secrets Manager rotate automatically every 30 days using a dual-key grace window (`api_key` + `previous_api_key`) so ECS Fargate tasks experience zero downtime during rotation.
