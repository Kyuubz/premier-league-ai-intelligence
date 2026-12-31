resource "azurerm_cognitive_account" "foundry" {
  name                       = var.foundry_account_name
  location                   = azurerm_resource_group.rg.location
  resource_group_name        = azurerm_resource_group.rg.name
  kind                       = "AIServices"
  sku_name                   = "S0"
  custom_subdomain_name      = var.foundry_account_name
  local_auth_enabled         = false
  project_management_enabled = true

  identity {
    type = "SystemAssigned"
  }
}

resource "azurerm_cognitive_account_project" "project" {
  name                 = var.foundry_project_name
  location             = azurerm_cognitive_account.foundry.location
  cognitive_account_id = azurerm_cognitive_account.foundry.id
  display_name         = var.foundry_project_name

  identity {
    type = "SystemAssigned"
  }
}

resource "azurerm_cognitive_deployment" "chat" {
  name                 = var.foundry_chat_deployment_name
  cognitive_account_id = azurerm_cognitive_account.foundry.id

  model {
    format  = "OpenAI"
    name    = var.foundry_chat_model_name
    version = var.foundry_chat_model_version
  }

  sku {
    name     = "Standard"
    capacity = 1
  }
}

resource "azurerm_cognitive_deployment" "embed" {
  count                = var.foundry_embedding_enabled ? 1 : 0
  name                 = var.foundry_embed_deployment_name
  cognitive_account_id = azurerm_cognitive_account.foundry.id

  model {
    format  = "OpenAI"
    name    = var.foundry_embed_model_name
    version = var.foundry_embed_model_version
  }

  sku {
    name     = "GlobalStandard"
    capacity = 30
  }

  depends_on = [azurerm_cognitive_deployment.chat]
}

# Built-in "Azure AI User" (renamed "Foundry User" in portal: 53ca6127-db72-4b80-b1b0-d745d6d5456d)
resource "azurerm_role_assignment" "api_foundry_user" {
  scope              = azurerm_cognitive_account.foundry.id
  role_definition_id = "/subscriptions/${var.subscription_id}/providers/Microsoft.Authorization/roleDefinitions/53ca6127-db72-4b80-b1b0-d745d6d5456d"
  principal_id       = azurerm_container_app.api.identity[0].principal_id
}

resource "azurerm_role_assignment" "worker_foundry_user" {
  scope              = azurerm_cognitive_account.foundry.id
  role_definition_id = "/subscriptions/${var.subscription_id}/providers/Microsoft.Authorization/roleDefinitions/53ca6127-db72-4b80-b1b0-d745d6d5456d"
  principal_id       = azurerm_container_app.worker.identity[0].principal_id
}