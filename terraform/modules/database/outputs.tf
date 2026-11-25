output "db_endpoint" {
  value = aws_db_instance.postgres.address
}

output "db_port" {
  value = aws_db_instance.postgres.port
}

output "db_name" {
  value = aws_db_instance.postgres.db_name
}

output "db_secret_arn" {
  value       = aws_db_instance.postgres.master_user_secret[0].secret_arn
  description = "AWS-managed Secrets Manager ARN with automated master password rotation."
}

output "rds_security_group_id" {
  value = aws_security_group.rds.id
}
