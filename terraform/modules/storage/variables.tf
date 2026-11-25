variable "name_prefix" {
  type = string
}

variable "aws_region" {
  type = string
}

variable "force_destroy_bucket" {
  type    = bool
  default = false
}

variable "tags" {
  type    = map(string)
  default = {}
}
