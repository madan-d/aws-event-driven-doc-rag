output "lambda_function_name" {
  value = aws_lambda_function.ingestion.function_name
}

output "lambda_security_group_id" {
  value = aws_security_group.lambda.id
}

output "dlq_url" {
  value = aws_sqs_queue.dlq.url
}
