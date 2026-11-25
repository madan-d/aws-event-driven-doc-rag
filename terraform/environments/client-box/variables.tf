variable "client_slug" {
  type        = string
  default     = "acme-corp"
  description = "Short lowercase client identifier for single-tenant isolation."
}

variable "environment" {
  type    = string
  default = "prod"
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "vpc_cidr" {
  type    = string
  default = "10.42.0.0/16"
}

variable "enable_airgapped_mode" {
  type        = bool
  default     = true
  description = "Keep all compute private with VPC Endpoints and zero internet egress."
}

variable "internal_only_alb" {
  type        = bool
  default     = true
  description = "Expose RAG API only inside the client VPC (via PrivateLink/VPN/DirectConnect)."
}

variable "image_tag" {
  type        = string
  default     = "v0.1.0"
  description = "Immutable container tag pushed to ECR for API and Ingestion images."
}

variable "ai_provider" {
  type    = string
  default = "bedrock"
}

variable "bedrock_embedding_model_id" {
  type    = string
  default = "amazon.titan-embed-text-v2:0"
}

variable "bedrock_chat_model_id" {
  type    = string
  default = "anthropic.claude-3-5-sonnet-20241022-v2:0"
}

variable "embedding_dim" {
  type    = number
  default = 1024
}

variable "gemini_api_key" {
  type      = string
  default   = ""
  sensitive = true
}

variable "secret_rotation_days" {
  type    = number
  default = 30
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "db_multi_az" {
  type    = bool
  default = false
}

variable "skip_final_snapshot" {
  type    = bool
  default = true
}

variable "deletion_protection" {
  type    = bool
  default = false
}

variable "force_destroy_bucket" {
  type    = bool
  default = false
}

variable "api_desired_count" {
  type    = number
  default = 2
}

variable "api_max_count" {
  type    = number
  default = 6
}
