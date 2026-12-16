variable "environment" {
  description = "Explicit identifier for the isolated Docker foundation."
  type        = string
  nullable    = false

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,22}[a-z0-9]$|^[a-z]$", var.environment))
    error_message = "Use 1 to 24 lowercase letters, digits or hyphens, beginning with a letter and ending with a letter or digit."
  }
}

variable "monitoring" {
  description = "Provision the Prometheus history volume."
  type        = bool
  default     = false
  nullable    = false
}

variable "foundation_id" {
  description = "Nonsecret ownership identifier generated for the local state."
  type        = string
  nullable    = false

  validation {
    condition     = can(regex("^[0-9a-f]{32}$", var.foundation_id))
    error_message = "Use a 32-character lowercase hexadecimal ownership identifier."
  }
}

variable "docker_host" {
  description = "Explicit local Docker socket or Windows named pipe."
  type        = string
  nullable    = false

  validation {
    condition     = can(regex("^npipe:////\\./pipe/(docker_engine|dockerDesktopLinuxEngine)$|^unix:///[a-zA-Z0-9_./-]+\\.sock$", var.docker_host))
    error_message = "Use a local Docker Unix socket or Docker Desktop Linux engine named pipe."
  }
}
