variable "name_prefix" { type = string }
variable "environment" { type = string }
variable "tenant_id" { type = string }
variable "aws_region" { type = string }
variable "vpc_id" { type = string }
variable "vpc_cidr" { type = string }
variable "private_app_subnet_ids" { type = list(string) }
variable "public_subnet_ids" {
  type    = list(string)
  default = []
}
variable "enable_airgapped_mode" { type = bool }
variable "internal_only_alb" {
  type    = bool
  default = true
}
variable "allowed_ingress_cidr" {
  type    = string
  default = "10.42.0.0/16"
}
variable "kms_key_arn" { type = string }
variable "api_image_uri" { type = string }
variable "ai_provider" { type = string }
variable "bedrock_embedding_model_id" { type = string }
variable "bedrock_chat_model_id" { type = string }
variable "embedding_dim" { type = number }
variable "db_secret_arn" { type = string }
variable "db_host" { type = string }
variable "db_port" { type = number }
variable "db_name" { type = string }
variable "api_secret_arn" { type = string }
variable "s3_bucket_id" { type = string }
variable "task_cpu" {
  type    = number
  default = 512
}
variable "task_memory" {
  type    = number
  default = 1024
}
variable "desired_count" {
  type    = number
  default = 2
}
variable "max_count" {
  type    = number
  default = 6
}
variable "tags" {
  type    = map(string)
  default = {}
}
