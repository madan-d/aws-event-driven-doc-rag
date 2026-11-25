variable "name_prefix" {
  type = string
}

variable "vpc_id" {
  type = string
}

variable "isolated_db_subnet_ids" {
  type = list(string)
}

variable "allowed_security_group_ids" {
  type        = list(string)
  description = "Security group IDs (Ingestion Lambda + ECS API) allowed on port 5432."
}

variable "kms_key_arn" {
  type = string
}

variable "db_name" {
  type    = string
  default = "rag_db"
}

variable "master_username" {
  type    = string
  default = "rag_admin"
}

variable "instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "allocated_storage_gb" {
  type    = number
  default = 20
}

variable "multi_az" {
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

variable "tags" {
  type    = map(string)
  default = {}
}
