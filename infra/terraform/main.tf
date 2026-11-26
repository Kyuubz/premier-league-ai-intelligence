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

resource "azurerm_resource_group" "tactical" {
  name     = "rg-tactical-ai-${var.environment}"
  location = var.location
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

resource "azurerm_kubernetes_cluster" "tactical" {
  name                = "aks-tactical-ai-${var.environment}"
  location            = azurerm_resource_group.tactical.location
  resource_group_name = azurerm_resource_group.tactical.name
  dns_prefix          = "tactical-ai-${var.environment}"

  default_node_pool {
    name       = "system"
    node_count = 2
    vm_size    = "Standard_B2s"
  }

  identity {
    type = "SystemAssigned"
  }
}
