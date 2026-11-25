variable "name_prefix" {
  type        = string
  description = "Resource naming prefix for this single-tenant deployment."
}

variable "aws_region" {
  type        = string
  description = "AWS region for VPC and PrivateLink endpoints."
}

variable "vpc_cidr" {
  type        = string
  default     = "10.42.0.0/16"
  description = "CIDR block for the isolated client VPC."
}

variable "enable_airgapped_mode" {
  type        = bool
  default     = true
  description = "When true, omits IGW/NAT Gateway and routes all AWS service traffic over VPC endpoints."
}

variable "tags" {
  type        = map(string)
  default     = {}
  description = "Common tags applied to all resources."
}
