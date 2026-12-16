output "network" {
  value = {
    name = docker_network.local.name
    id   = docker_network.local.id
  }
}

output "volumes" {
  value = { for role, volume in docker_volume.storage : role => volume.name }
}
