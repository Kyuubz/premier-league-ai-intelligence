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