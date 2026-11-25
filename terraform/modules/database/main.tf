resource "aws_db_subnet_group" "this" {
  name       = "${var.name_prefix}-db-subnets"
  subnet_ids = var.isolated_db_subnet_ids

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-db-subnets"
  })
}

resource "aws_security_group" "rds" {
  name        = "${var.name_prefix}-rds-sg"
  description = "Restrict PostgreSQL + pgvector access strictly to private app security groups"
  vpc_id      = var.vpc_id

  dynamic "ingress" {
    for_each = var.allowed_security_group_ids
    content {
      description     = "PostgreSQL from authorized compute SG"
      from_port       = 5432
      to_port         = 5432
      protocol        = "tcp"
      security_groups = [ingress.value]
    }
  }

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-rds-sg"
  })
}

resource "aws_db_instance" "postgres" {
  identifier                    = "${var.name_prefix}-pgvector"
  engine                        = "postgres"
  engine_version                = "16.4"
  instance_class                = var.instance_class
  allocated_storage             = var.allocated_storage_gb
  max_allocated_storage         = var.allocated_storage_gb * 2
  storage_type                  = "gp3"
  storage_encrypted             = true
  kms_key_id                    = var.kms_key_arn
  db_name                       = var.db_name
  username                      = var.master_username
  manage_master_user_password   = true
  master_user_secret_kms_key_id = var.kms_key_arn
  db_subnet_group_name          = aws_db_subnet_group.this.name
  vpc_security_group_ids        = [aws_security_group.rds.id]
  publicly_accessible           = false
  multi_az                      = var.multi_az
  backup_retention_period       = 7
  skip_final_snapshot           = var.skip_final_snapshot
  final_snapshot_identifier     = var.skip_final_snapshot ? null : "${var.name_prefix}-final-snapshot"
  deletion_protection           = var.deletion_protection
  auto_minor_version_upgrade    = true

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-pgvector"
  })
}
