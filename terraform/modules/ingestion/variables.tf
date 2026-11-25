variable "name_prefix" { type = string }
variable "environment" { type = string }
variable "tenant_id" { type = string }
variable "aws_region" { type = string }
variable "vpc_id" { type = string }
variable "vpc_cidr" { type = string }
variable "private_app_subnet_ids" { type = list(string) }
variable "enable_airgapped_mode" { type = bool }
variable "kms_key_arn" { type = string }
variable "s3_bucket_id" { type = string }
variable "s3_bucket_arn" { type = string }
variable "s3_raw_prefix" {
  type    = string
  default = "raw/"
}
variable "ingestion_image_uri" { type = string }
variable "ai_provider" { type = string }
variable "bedrock_embedding_model_id" { type = string }
variable "embedding_dim" { type = number }
variable "db_secret_arn" { type = string }
variable "db_host" { type = string }
variable "db_port" { type = number }
variable "db_name" { type = string }
variable "api_secret_arn" { type = string }
variable "tags" {
  type    = map(string)
  default = {}
}
