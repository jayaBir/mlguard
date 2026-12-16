provider "docker" {
  host = var.docker_host
}

module "foundation" {
  source = "../../modules/docker-foundation"

  environment   = var.environment
  monitoring    = var.monitoring
  foundation_id = var.foundation_id
}
