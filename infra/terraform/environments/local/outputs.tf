output "environment" {
  value = var.environment
}

output "network" {
  value = module.foundation.network
}

output "volumes" {
  value = module.foundation.volumes
}
