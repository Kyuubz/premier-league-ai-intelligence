terraform {
  required_version = ">= 1.6.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.110"
    }
  }
}

provider "azurerm" {
  features {}
}

variable "environment" {
  type    = string
  default = "prod"
}

variable "location" {
  type    = string
  default = "uksouth"
}

variable "postgres_admin_password" {
  type      = string
  sensitive = true
}

variable "container_image" {
  type    = string
  default = "ghcr.io/kyuubz/tactical-ai:latest"
}

resource "azurerm_resource_group" "tactical" {
  name     = "rg-tactical-ai-${var.environment}"
  location = var.location
}

resource "azurerm_log_analytics_workspace" "tactical" {
  name                = "law-tactical-ai-${var.environment}"
  location            = azurerm_resource_group.tactical.location
  resource_group_name = azurerm_resource_group.tactical.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
}

resource "azurerm_servicebus_namespace" "tactical" {
  name                = "sb-tactical-ai-${var.environment}"
  location            = azurerm_resource_group.tactical.location
  resource_group_name = azurerm_resource_group.tactical.name
  sku                 = "Standard"
}

resource "azurerm_servicebus_queue" "match_events_fifo" {
  name                                 = "match-events-fifo"
  namespace_id                         = azurerm_servicebus_namespace.tactical.id
  requires_session                     = true
  dead_lettering_on_message_expiration = true
  max_delivery_count                   = 5
}

resource "azurerm_postgresql_flexible_server" "tactical" {
  name                   = "psql-tactical-ai-${var.environment}"
  resource_group_name    = azurerm_resource_group.tactical.name
  location               = azurerm_resource_group.tactical.location
  version                = "16"
  administrator_login    = "tactical_admin"
  administrator_password = var.postgres_admin_password
  storage_mb             = 32768
  sku_name               = "B_Standard_B1ms"
}

resource "azurerm_postgresql_flexible_server_configuration" "pgvector" {
  name      = "azure.extensions"
  server_id = azurerm_postgresql_flexible_server.tactical.id
  value     = "VECTOR"
}

resource "azurerm_container_app_environment" "tactical" {
  name                       = "cae-tactical-ai-${var.environment}"
  location                   = azurerm_resource_group.tactical.location
  resource_group_name        = azurerm_resource_group.tactical.name
  log_analytics_workspace_id = azurerm_log_analytics_workspace.tactical.id
}

resource "azurerm_container_app" "api" {
  name                         = "ca-tactical-api-${var.environment}"
  container_app_environment_id = azurerm_container_app_environment.tactical.id
  resource_group_name          = azurerm_resource_group.tactical.name
  revision_mode                = "Single"

  template {
    min_replicas = 0
    max_replicas = 5

    container {
      name   = "tactical-api"
      image  = var.container_image
      cpu    = 0.5
      memory = "1Gi"
    }
  }

  ingress {
    external_enabled = true
    target_port      = 8000
    transport        = "auto"

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }
}

resource "azurerm_container_app" "session_worker" {
  name                         = "ca-tactical-worker-${var.environment}"
  container_app_environment_id = azurerm_container_app_environment.tactical.id
  resource_group_name          = azurerm_resource_group.tactical.name
  revision_mode                = "Single"

  secret {
    name  = "sb-connection-string"
    value = azurerm_servicebus_namespace.tactical.default_primary_connection_string
  }

  template {
    min_replicas = 0
    max_replicas = 10

    container {
      name    = "session-worker"
      image   = var.container_image
      cpu     = 0.5
      memory  = "1Gi"
      command = ["python", "-m", "src.messaging.servicebus_adapter"]

      env {
        name        = "AZURE_SERVICEBUS_CONNECTION_STRING"
        secret_name = "sb-connection-string"
      }
    }

    custom_scale_rule {
      name             = "servicebus-fifo-scaler"
      custom_rule_type = "azure-servicebus"
      metadata = {
        queueName    = azurerm_servicebus_queue.match_events_fifo.name
        messageCount = "5"
      }
      authentication {
        secret_name       = "sb-connection-string"
        trigger_parameter = "connection"
      }
    }
  }
}
