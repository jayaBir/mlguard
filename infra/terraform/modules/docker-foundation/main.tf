locals {
  prefix = "mlguard-tf-${var.environment}"
  roles  = toset(concat(["tracking", "governance", "training", "drift"], var.monitoring ? ["metrics"] : []))
  labels = {
    "org.mlguard.application" = "MLGuard"
    "org.mlguard.managed-by"  = "Terraform"
    "org.mlguard.environment" = var.environment
    "org.mlguard.foundation"  = var.foundation_id
  }
}

resource "docker_network" "local" {
  name   = local.prefix
  driver = "bridge"

  dynamic "labels" {
    for_each = merge(local.labels, { "org.mlguard.purpose" = "network" })
    content {
      label = labels.key
      value = labels.value
    }
  }
}

resource "docker_volume" "storage" {
  for_each = local.roles
  name     = "${local.prefix}-${each.key}"
  driver   = "local"

  dynamic "labels" {
    for_each = merge(local.labels, { "org.mlguard.purpose" = each.key })
    content {
      label = labels.key
      value = labels.value
    }
  }
}
