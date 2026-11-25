data "aws_caller_identity" "current" {}

data "aws_iam_policy_document" "kms" {
  statement {
    sid       = "AllowAccountRootAdmin"
    effect    = "Allow"
    actions   = ["kms:*"]
    resources = ["*"]

    principals {
      type        = "AWS"
      identifiers = ["arn:aws:iam::${data.aws_caller_identity.current.account_id}:root"]
    }
  }

  statement {
    sid    = "AllowCloudWatchLogsEncryption"
    effect = "Allow"
    actions = [
      "kms:Encrypt*",
      "kms:Decrypt*",
      "kms:ReEncrypt*",
      "kms:GenerateDataKey*",
      "kms:Describe*",
    ]
    resources = ["*"]

    principals {
      type        = "Service"
      identifiers = ["logs.${var.aws_region}.amazonaws.com"]
    }
  }
}

resource "aws_kms_key" "tenant" {
  description             = "Customer-managed KMS key for ${var.name_prefix} S3, RDS, Secrets, and Logs"
  deletion_window_in_days = 14
  enable_key_rotation     = true
  policy                  = data.aws_iam_policy_document.kms.json

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-cmk"
  })
}

resource "aws_kms_alias" "tenant" {
  name          = "alias/${var.name_prefix}-cmk"
  target_key_id = aws_kms_key.tenant.key_id
}

resource "aws_s3_bucket" "raw_docs" {
  bucket        = "${var.name_prefix}-raw-docs-${data.aws_caller_identity.current.account_id}"
  force_destroy = var.force_destroy_bucket

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-raw-docs"
  })
}

resource "aws_s3_bucket_public_access_block" "raw_docs" {
  bucket                  = aws_s3_bucket.raw_docs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "raw_docs" {
  bucket = aws_s3_bucket.raw_docs.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "raw_docs" {
  bucket = aws_s3_bucket.raw_docs.id
  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.tenant.arn
      sse_algorithm     = "aws:kms"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "raw_docs" {
  bucket = aws_s3_bucket.raw_docs.id

  rule {
    id     = "expire-noncurrent-versions"
    status = "Enabled"

    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

data "aws_iam_policy_document" "bucket_tls" {
  statement {
    sid       = "DenyInsecureTransport"
    effect    = "Deny"
    actions   = ["s3:*"]
    resources = [aws_s3_bucket.raw_docs.arn, "${aws_s3_bucket.raw_docs.arn}/*"]

    principals {
      type        = "*"
      identifiers = ["*"]
    }

    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "raw_docs" {
  bucket = aws_s3_bucket.raw_docs.id
  policy = data.aws_iam_policy_document.bucket_tls.json
}

# Emit S3 Object Created / Deleted events directly to Amazon EventBridge
resource "aws_s3_bucket_notification" "eventbridge" {
  bucket      = aws_s3_bucket.raw_docs.id
  eventbridge = true
}

resource "aws_ecr_repository" "api" {
  name                 = "${var.name_prefix}-rag-api"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "KMS"
    kms_key         = aws_kms_key.tenant.arn
  }

  tags = var.tags
}

resource "aws_ecr_repository" "ingestion" {
  name                 = "${var.name_prefix}-rag-ingestion"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "KMS"
    kms_key         = aws_kms_key.tenant.arn
  }

  tags = var.tags
}

resource "aws_ecr_lifecycle_policy" "cleanup" {
  for_each   = { api = aws_ecr_repository.api.name, ingestion = aws_ecr_repository.ingestion.name }
  repository = each.value

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Retain only last 10 tagged images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 10
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}
