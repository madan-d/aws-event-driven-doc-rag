output "vpc_id" {
  value = module.vpc.vpc_id
}

output "s3_ingestion_bucket" {
  value = module.storage.s3_bucket_id
}

output "ecr_api_repository_url" {
  value = module.storage.ecr_api_repository_url
}

output "ecr_ingestion_repository_url" {
  value = module.storage.ecr_ingestion_repository_url
}

output "api_endpoint_url" {
  value = "http://${module.api_ecs.alb_dns_name}"
}

output "ingestion_lambda_name" {
  value = module.ingestion.lambda_function_name
}

output "ingestion_dlq_url" {
  value = module.ingestion.dlq_url
}

output "api_secret_arn" {
  value = module.secrets.api_secret_arn
}

output "db_secret_arn" {
  value = module.database.db_secret_arn
}
