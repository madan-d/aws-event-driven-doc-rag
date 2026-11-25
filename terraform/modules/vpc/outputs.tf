output "vpc_id" {
  value = aws_vpc.this.id
}

output "vpc_cidr" {
  value = aws_vpc.this.cidr_block
}

output "private_app_subnet_ids" {
  value = aws_subnet.private_app[*].id
}

output "isolated_db_subnet_ids" {
  value = aws_subnet.isolated_db[*].id
}

output "public_subnet_ids" {
  value = aws_subnet.public[*].id
}
