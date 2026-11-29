"""Public inference contracts derived from the training feature names."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model

from mlguard.data.ingestion import FEATURE_NAMES

FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Observation = create_model(
    "Observation",
    __config__=ConfigDict(extra="forbid"),
    **{
        f"feature_{i}": (FiniteNumber, Field(alias=name))
        for i, name in enumerate(FEATURE_NAMES)
    },
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observations: list[Observation] = Field(min_length=1)


class Prediction(BaseModel):
    predicted_class: int
    label: str
    probabilities: dict[str, float]
    model_version: str
    request_id: str


class BatchPrediction(BaseModel):
    model_version: str
    request_id: str
    predictions: list[Prediction]
