output "kms_key_arn" {
  value = aws_kms_key.tenant.arn
}

output "s3_bucket_id" {
  value = aws_s3_bucket.raw_docs.id
}

output "s3_bucket_arn" {
  value = aws_s3_bucket.raw_docs.arn
}

output "ecr_api_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "ecr_ingestion_repository_url" {
  value = aws_ecr_repository.ingestion.repository_url
}
