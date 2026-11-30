resource "random_password" "initial_api_key" {
  length  = 40
  special = false
}

resource "aws_secretsmanager_secret" "api_credentials" {
  name                    = "${var.name_prefix}/api-credentials"
  description             = "Single-tenant RAG API credentials with automated 30-day rotation"
  kms_key_id              = var.kms_key_arn
  recovery_window_in_days = 0

  tags = merge(var.tags, {
    Name = "${var.name_prefix}-api-credentials"
  })
}

resource "aws_secretsmanager_secret_version" "initial" {
  secret_id = aws_secretsmanager_secret.api_credentials.id
  secret_string = jsonencode({
    api_key          = random_password.initial_api_key.result
    previous_api_key = ""
    gemini_api_key   = var.gemini_api_key
  })

  lifecycle {
    ignore_changes = [secret_string]
  }
}

# Automated Secrets Manager rotation Lambda (implements createSecret/setSecret/testSecret/finishSecret)
data "archive_file" "rotator_zip" {
  type        = "zip"
  output_path = "${path.module}/rotator.zip"

  source {
    filename = "lambda_function.py"
    content  = <<-PY
import json
import os
import secrets
import boto3

sm = boto3.client("secretsmanager")


def lambda_handler(event, _context):
    arn = event["SecretId"]
    token = event["ClientRequestToken"]
    step = event["Step"]

    metadata = sm.describe_secret(SecretId=arn)
    versions = metadata.get("VersionIdsToStages", {})
    if token not in versions:
        raise ValueError(f"Secret version {token} has no stage for rotation.")
    if "AWSCURRENT" in versions[token]:
        return

    if step == "createSecret":
        current = json.loads(sm.get_secret_value(SecretId=arn, VersionStage="AWSCURRENT")["SecretString"])
        new_payload = {
            "api_key": secrets.token_urlsafe(32),
            "previous_api_key": current.get("api_key", ""),
            "gemini_api_key": current.get("gemini_api_key", ""),
        }
        sm.put_secret_value(
            SecretId=arn,
            ClientRequestToken=token,
            SecretString=json.dumps(new_payload),
            VersionStages=["AWSPENDING"],
        )
    elif step in ("setSecret", "testSecret"):
        # Stateless API keys are validated dynamically via AWSCURRENT with previous_api_key grace
        sm.get_secret_value(SecretId=arn, VersionId=token, VersionStage="AWSPENDING")
    elif step == "finishSecret":
        current_version = next(
            (v for v, stages in versions.items() if "AWSCURRENT" in stages),
            None,
        )
        if current_version != token:
            sm.update_secret_version_stage(
                SecretId=arn,
                VersionStage="AWSCURRENT",
                MoveToVersionId=token,
                RemoveFromVersionId=current_version,
            )
PY
  }
}

data "aws_iam_policy_document" "rotator_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "rotator" {
  name               = "${var.name_prefix}-secret-rotator-role"
  assume_role_policy = data.aws_iam_policy_document.rotator_assume.json
  tags               = var.tags
}

data "aws_iam_policy_document" "rotator" {
  statement {
    sid    = "ManageScopedApiSecretOnly"
    effect = "Allow"
    actions = [
      "secretsmanager:DescribeSecret",
      "secretsmanager:GetSecretValue",
      "secretsmanager:PutSecretValue",
      "secretsmanager:UpdateSecretVersionStage",
    ]
    resources = [aws_secretsmanager_secret.api_credentials.arn]
  }

  statement {
    sid    = "KmsForApiSecret"
    effect = "Allow"
    actions = [
      "kms:Decrypt",
      "kms:GenerateDataKey",
    ]
    resources = [var.kms_key_arn]
  }

  statement {
    sid    = "CloudWatchLogs"
    effect = "Allow"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
    ]
    resources = ["arn:aws:logs:${var.aws_region}:*:log-group:/aws/lambda/${var.name_prefix}-secret-rotator:*"]
  }
}

resource "aws_iam_role_policy" "rotator" {
  name   = "${var.name_prefix}-secret-rotator-policy"
  role   = aws_iam_role.rotator.id
  policy = data.aws_iam_policy_document.rotator.json
}

resource "aws_lambda_function" "rotator" {
  function_name    = "${var.name_prefix}-secret-rotator"
  role             = aws_iam_role.rotator.arn
  runtime          = "python3.12"
  handler          = "lambda_function.lambda_handler"
  filename         = data.archive_file.rotator_zip.output_path
  source_code_hash = data.archive_file.rotator_zip.output_base64sha256
  timeout          = 30

  tags = var.tags
}

resource "aws_lambda_permission" "secretsmanager_invoke" {
  statement_id  = "AllowSecretsManagerInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.rotator.function_name
  principal     = "secretsmanager.amazonaws.com"
  source_arn    = aws_secretsmanager_secret.api_credentials.arn
}

resource "aws_secretsmanager_secret_rotation" "api_credentials" {
  secret_id           = aws_secretsmanager_secret.api_credentials.id
  rotation_lambda_arn = aws_lambda_function.rotator.arn

  rotation_rules {
    automatically_after_days = var.rotation_days
  }

  depends_on = [aws_lambda_permission.secretsmanager_invoke]
}
