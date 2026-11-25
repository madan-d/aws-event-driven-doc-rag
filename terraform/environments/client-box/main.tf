terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.60"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.5"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

locals {
  name_prefix = "${var.client_slug}-${var.environment}"
  common_tags = {
    Project     = "client-in-a-box-rag"
    Tenant      = var.client_slug
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

module "vpc" {
  source = "../../modules/vpc"

  name_prefix           = local.name_prefix
  aws_region            = var.aws_region
  vpc_cidr              = var.vpc_cidr
  enable_airgapped_mode = var.enable_airgapped_mode
  tags                  = local.common_tags
}

module "storage" {
  source = "../../modules/storage"

  name_prefix          = local.name_prefix
  aws_region           = var.aws_region
  force_destroy_bucket = var.force_destroy_bucket
  tags                 = local.common_tags
}

module "secrets" {
  source = "../../modules/secrets"

  name_prefix    = local.name_prefix
  aws_region     = var.aws_region
  kms_key_arn    = module.storage.kms_key_arn
  rotation_days  = var.secret_rotation_days
  gemini_api_key = var.gemini_api_key
  tags           = local.common_tags
}

module "database" {
  source = "../../modules/database"

  name_prefix                = local.name_prefix
  vpc_id                     = module.vpc.vpc_id
  isolated_db_subnet_ids     = module.vpc.isolated_db_subnet_ids
  allowed_security_group_ids = []
  kms_key_arn                = module.storage.kms_key_arn
  instance_class             = var.db_instance_class
  multi_az                   = var.db_multi_az
  skip_final_snapshot        = var.skip_final_snapshot
  deletion_protection        = var.deletion_protection
  tags                       = local.common_tags
}

module "ingestion" {
  source = "../../modules/ingestion"

  name_prefix                = local.name_prefix
  environment                = var.environment
  tenant_id                  = var.client_slug
  aws_region                 = var.aws_region
  vpc_id                     = module.vpc.vpc_id
  vpc_cidr                   = module.vpc.vpc_cidr
  private_app_subnet_ids     = module.vpc.private_app_subnet_ids
  enable_airgapped_mode      = var.enable_airgapped_mode
  kms_key_arn                = module.storage.kms_key_arn
  s3_bucket_id               = module.storage.s3_bucket_id
  s3_bucket_arn              = module.storage.s3_bucket_arn
  ingestion_image_uri        = "${module.storage.ecr_ingestion_repository_url}:${var.image_tag}"
  ai_provider                = var.ai_provider
  bedrock_embedding_model_id = var.bedrock_embedding_model_id
  embedding_dim              = var.embedding_dim
  db_secret_arn              = module.database.db_secret_arn
  db_host                    = module.database.db_endpoint
  db_port                    = module.database.db_port
  db_name                    = module.database.db_name
  api_secret_arn             = module.secrets.api_secret_arn
  tags                       = local.common_tags
}

module "api_ecs" {
  source = "../../modules/api_ecs"

  name_prefix                = local.name_prefix
  environment                = var.environment
  tenant_id                  = var.client_slug
  aws_region                 = var.aws_region
  vpc_id                     = module.vpc.vpc_id
  vpc_cidr                   = module.vpc.vpc_cidr
  private_app_subnet_ids     = module.vpc.private_app_subnet_ids
  public_subnet_ids          = module.vpc.public_subnet_ids
  enable_airgapped_mode      = var.enable_airgapped_mode
  internal_only_alb          = var.internal_only_alb
  kms_key_arn                = module.storage.kms_key_arn
  api_image_uri              = "${module.storage.ecr_api_repository_url}:${var.image_tag}"
  ai_provider                = var.ai_provider
  bedrock_embedding_model_id = var.bedrock_embedding_model_id
  bedrock_chat_model_id      = var.bedrock_chat_model_id
  embedding_dim              = var.embedding_dim
  db_secret_arn              = module.database.db_secret_arn
  db_host                    = module.database.db_endpoint
  db_port                    = module.database.db_port
  db_name                    = module.database.db_name
  api_secret_arn             = module.secrets.api_secret_arn
  s3_bucket_id               = module.storage.s3_bucket_id
  desired_count              = var.api_desired_count
  max_count                  = var.api_max_count
  tags                       = local.common_tags
}

# Attach zero-trust DB ingress rules after compute SGs exist (avoids module cycle)
resource "aws_vpc_security_group_ingress_rule" "rds_from_ingestion_lambda" {
  security_group_id            = module.database.rds_security_group_id
  referenced_security_group_id = module.ingestion.lambda_security_group_id
  from_port                    = 5432
  to_port                      = 5432
  ip_protocol                  = "tcp"
  description                  = "PostgreSQL from ingestion Lambda"
}

resource "aws_vpc_security_group_ingress_rule" "rds_from_ecs_api" {
  security_group_id            = module.database.rds_security_group_id
  referenced_security_group_id = module.api_ecs.ecs_security_group_id
  from_port                    = 5432
  to_port                      = 5432
  ip_protocol                  = "tcp"
  description                  = "PostgreSQL from ECS Fargate RAG API"
}
