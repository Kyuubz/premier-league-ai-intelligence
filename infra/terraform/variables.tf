variable "subscription_id" {
  description = "Azure Subscription ID (required by azurerm 4.x provider)"
  type        = string
  default     = "00000000-0000-0000-0000-000000000000"
}

variable "project_name" {
  description = "Base name for Tactical Football AI Engine resources"
  type        = string
  default     = "tactical-football-ai"
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "uksouth"
}

variable "image_tag" {
  description = "Pinned container image tag deployed to Azure Container Apps"
  type        = string
  default     = "v0.2.1"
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

variable "openai_api_key" {
  description = "Optional OpenAI API key for hybrid synthesis"
  type        = string
  default     = ""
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
  default     = "gpt-4o-mini"
}

variable "foundry_chat_model_name" {
  description = "Model name for the Foundry chat deployment"
  type        = string
  default     = "gpt-4o-mini"
}

variable "foundry_chat_model_version" {
  description = "Model version for the Foundry chat deployment"
  type        = string
  default     = "2024-07-18"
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