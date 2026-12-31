output "api_fqdn" {
  description = "Public FQDN of the Tactical API Container App"
  value       = azurerm_container_app.api.ingress[0].fqdn
}

output "foundry_project_endpoint" {
  description = "Azure AI Foundry project endpoint for Managed Identity SDK clients"
  value       = local.foundry_project_endpoint
}

output "foundry_chat_deployment" {
  description = "Active Foundry chat deployment name"
  value       = azurerm_cognitive_deployment.chat.name
}

output "foundry_embed_deployment" {
  description = "Active Foundry embedding deployment name"
  value       = var.foundry_embedding_enabled ? azurerm_cognitive_deployment.embed[0].name : ""
}