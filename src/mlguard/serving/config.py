"""Validated serving settings loaded only when the service starts."""

import json
import os
from ipaddress import ip_address
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlguard.config import _ConfigLoader
from mlguard.tracking.client import validate_tracking_uri


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    tracking_uri: str = "http://127.0.0.1:5000"
    audit_path: str = ".mlguard/audit.sqlite"
    policy_path: str = "configs/governance.yaml"
    model_name: Literal["mlguard-classifier"] = "mlguard-classifier"
    alias: Literal["champion"] = "champion"
    allow_compose: bool = False
    allow_kubernetes: bool = False
    refresh_interval: float = Field(default=5.0, ge=0, le=600)
    verification_max_age: float = Field(default=30.0, gt=0, le=3600)
    connection_timeout: int = Field(default=5, ge=1, le=30)
    retry_interval: float = Field(default=2.0, gt=0, le=60)
    wait_for_initial: bool = False
    max_batch_size: int = Field(default=64, ge=1, le=1024)
    max_body_bytes: int = Field(default=262144, ge=2048, le=8388608)
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    environment: str = "local"

    @model_validator(mode="after")
    def validate_deployment(self) -> Self:
        validate_tracking_uri(
            self.tracking_uri,
            allow_compose=self.allow_compose,
            allow_kubernetes=self.allow_kubernetes,
        )
        if self.host != "localhost":
            ip_address(self.host)
        if self.refresh_interval >= self.verification_max_age:
            raise ValueError(
                "refresh_interval must be shorter than verification_max_age"
            )
        for setting in (self.host, self.audit_path, self.policy_path, self.environment):
            if not setting.strip() or "\0" in setting:
                raise ValueError("Host, paths and environment must be nonempty")
        return self


def load_settings(path: Path | None = None) -> Settings:
    """Apply defaults, YAML, then MLGUARD_SERVING_<FIELD> overrides."""
    path = path or Path(os.getenv("MLGUARD_SERVING_CONFIG", "configs/serving.yaml"))
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    if not isinstance(data, dict):
        raise ValueError("Serving configuration must be a mapping")
    for name, field in Settings.model_fields.items():
        value = os.getenv(f"MLGUARD_SERVING_{name.upper()}")
        if value is not None:
            data[name] = (
                json.loads(value) if field.annotation in (bool, int, float) else value
            )
    return Settings.model_validate(data)
