locals {
  function_name = "${var.name_prefix}-ingestion-worker"
}

resource "aws_sqs_queue" "dlq" {
  name                      = "${var.name_prefix}-ingestion-dlq"
  kms_master_key_id         = var.kms_key_arn
  message_retention_seconds = 1209600 # 14 days

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-ingestion-dlq"
  })
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${local.function_name}"
  retention_in_days = 30
  kms_key_id        = var.kms_key_arn

  tags = var.tags
}

resource "aws_security_group" "lambda" {
  name        = "${var.name_prefix}-ingestion-lambda-sg"
  description = "Private egress SG for S3 ingestion Lambda"
  vpc_id      = var.vpc_id

  egress {
    description = "PostgreSQL + pgvector inside VPC"
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = [var.vpc_cidr]
  }

  egress {
    description = "HTTPS to AWS PrivateLink VPC endpoints (or NAT)"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = [var.enable_airgapped_mode ? var.vpc_cidr : "0.0.0.0/0"]
  }

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-ingestion-lambda-sg"
  })
}

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.name_prefix}-ingestion-lambda-role"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
  tags               = var.tags
}

data "aws_iam_policy_document" "lambda_least_privilege" {
  statement {
    sid    = "ReadRawDocsOnly"
    effect = "Allow"
    actions = [
      "s3:GetObject",
      "s3:GetObjectVersion",
    ]
    resources = ["${var.s3_bucket_arn}/${var.s3_raw_prefix}*"]
  }

  statement {
    sid    = "DecryptTenantKmsViaAwsServices"
    effect = "Allow"
    actions = [
      "kms:Decrypt",
      "kms:GenerateDataKey",
    ]
    resources = [var.kms_key_arn]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values = [
        "s3.${var.aws_region}.amazonaws.com",
        "secretsmanager.${var.aws_region}.amazonaws.com",
        "sqs.${var.aws_region}.amazonaws.com",
      ]
    }
  }

  statement {
    sid       = "ReadScopedSecrets"
    effect    = "Allow"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = compact([var.db_secret_arn, var.api_secret_arn])
  }

  statement {
    sid       = "InvokeBedrockEmbeddingModelOnly"
    effect    = "Allow"
    actions   = ["bedrock:InvokeModel"]
    resources = ["arn:aws:bedrock:${var.aws_region}::foundation-model/${var.bedrock_embedding_model_id}"]
  }

  statement {
    sid       = "SendFailedEventsToDlq"
    effect    = "Allow"
    actions   = ["sqs:SendMessage"]
    resources = [aws_sqs_queue.dlq.arn]
  }

  statement {
    sid    = "VpcEniLifecycle"
    effect = "Allow"
    actions = [
      "ec2:CreateNetworkInterface",
      "ec2:DescribeNetworkInterfaces",
      "ec2:DeleteNetworkInterface",
      "ec2:AssignPrivateIpAddresses",
      "ec2:UnassignPrivateIpAddresses",
    ]
    resources = ["*"]
  }

  statement {
    sid    = "WriteScopedCloudWatchLogs"
    effect = "Allow"
    actions = [
      "logs:CreateLogStream",
      "logs:PutLogEvents",
    ]
    resources = ["${aws_cloudwatch_log_group.lambda.arn}:*"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "${var.name_prefix}-ingestion-least-privilege"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda_least_privilege.json
}

resource "aws_lambda_function" "ingestion" {
  function_name = local.function_name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = var.ingestion_image_uri
  timeout       = 120
  memory_size   = 1024

  vpc_config {
    subnet_ids         = var.private_app_subnet_ids
    security_group_ids = [aws_security_group.lambda.id]
  }

  dead_letter_config {
    target_arn = aws_sqs_queue.dlq.arn
  }

  environment {
    variables = {
      ENVIRONMENT                = var.environment
      TENANT_ID                  = var.tenant_id
      AWS_REGION_NAME            = var.aws_region
      AI_PROVIDER                = var.ai_provider
      BEDROCK_EMBEDDING_MODEL_ID = var.bedrock_embedding_model_id
      EMBEDDING_DIM              = tostring(var.embedding_dim)
      DB_SECRET_ARN              = var.db_secret_arn
      DB_HOST                    = var.db_host
      DB_PORT                    = tostring(var.db_port)
      DB_NAME                    = var.db_name
      API_SECRET_ARN             = var.api_secret_arn
      S3_BUCKET_NAME             = var.s3_bucket_id
      S3_RAW_PREFIX              = var.s3_raw_prefix
      LOG_LEVEL                  = "INFO"
    }
  }

  depends_on = [aws_cloudwatch_log_group.lambda]
  tags       = var.tags
}

resource "aws_cloudwatch_event_rule" "s3_ingest" {
  name        = "${var.name_prefix}-s3-doc-ingest"
  description = "Route S3 Object Created and Deleted events under raw/ prefix to ingestion Lambda"

  event_pattern = jsonencode({
    source      = ["aws.s3"]
    detail-type = ["Object Created", "Object Deleted"]
    detail = {
      bucket = {
        name = [var.s3_bucket_id]
      }
      object = {
        key = [{ prefix = var.s3_raw_prefix }]
      }
    }
  })

  tags = var.tags
}

resource "aws_cloudwatch_event_target" "lambda" {
  rule      = aws_cloudwatch_event_rule.s3_ingest.name
  target_id = "IngestionLambda"
  arn       = aws_lambda_function.ingestion.arn

  dead_letter_config {
    arn = aws_sqs_queue.dlq.arn
  }

  retry_policy {
    maximum_event_age_in_seconds = 3600
    maximum_retry_attempts       = 2
  }
}

resource "aws_lambda_permission" "eventbridge" {
  statement_id  = "AllowEventBridgeInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.ingestion.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.s3_ingest.arn
}
