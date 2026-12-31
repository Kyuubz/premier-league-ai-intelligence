variable "subscription_id" {
  description = "Azure Subscription ID for deployment"
  type        = string
}

variable "project_name" {
  description = "Base name for Tactical Football AI Engine resources"
  type        = string
  default     = "foundry-test"
}

variable "name_suffix" {
  description = "Deterministic suffix for globally named Azure resources"
  type        = string
  default     = "01"

  validation {
    condition     = can(regex("^[a-z0-9]+$", var.name_suffix))
    error_message = "name_suffix must contain only lowercase letters and numbers."
  }
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "uksouth"
}

variable "resource_group_name" {
  description = "Existing Azure resource group for this deployment"
  type        = string
  default     = "rg-foundry-test"
}

variable "foundry_account_name" {
  description = "Existing Azure AI Foundry account name"
  type        = string
  default     = "ai-foundry-test-uksouth"
}

variable "image_tag" {
  description = "Pinned container image tag deployed to Azure Container Apps"
  type        = string
}

variable "postgres_admin_login" {
  description = "PostgreSQL administrator username"
  type        = string
  default     = "tacticaladmin"
}

variable "postgres_admin_password" {
  description = "PostgreSQL administrator password"
  type        = string
  sensitive   = true
}

variable "stream_api_key" {
  description = "API key required via X-API-Key header for /api/v1/matches/{match_id}/stream"
  type        = string
  sensitive   = true
}

variable "foundry_project_name" {
  description = "Azure AI Foundry project name"
  type        = string
  default     = "proj-tactical-engine"
}

variable "foundry_chat_deployment_name" {
  description = "Deployment name for the Foundry chat model"
  type        = string
  default     = "smoke-chat"
}

variable "foundry_chat_model_name" {
  description = "Model name for the Foundry chat deployment"
  type        = string
  default     = "gpt-4.1-mini"
}

variable "foundry_chat_model_version" {
  description = "Model version for the Foundry chat deployment"
  type        = string
  default     = "2025-04-14"
}

variable "foundry_embedding_enabled" {
  description = "Whether to create a Foundry embedding deployment"
  type        = bool
  default     = false
}

variable "foundry_embed_deployment_name" {
  description = "Deployment name for the Foundry embedding model"
  type        = string
  default     = "text-embedding-3-small"
}

variable "foundry_embed_model_name" {
  description = "Model name for the Foundry embedding deployment"
  type        = string
  default     = "text-embedding-3-small"
}

variable "foundry_embed_model_version" {
  description = "Model version for the Foundry embedding deployment"
  type        = string
  default     = "1"
}