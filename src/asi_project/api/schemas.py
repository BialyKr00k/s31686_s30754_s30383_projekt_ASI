"""Schematy Pydantic API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # np. Customer Value (EXCLUDED) -> 422

    call_failure: int = Field(alias="Call Failure", ge=0)
    complains: int = Field(alias="Complains", ge=0, le=1)
    subscription_length: int = Field(alias="Subscription Length", ge=0)
    charge_amount: int = Field(alias="Charge Amount", ge=0, le=9)
    seconds_of_use: int = Field(alias="Seconds of Use", ge=0)
    frequency_of_use: int = Field(alias="Frequency of use", ge=0)
    frequency_of_sms: int = Field(alias="Frequency of SMS", ge=0)
    distinct_called_numbers: int = Field(alias="Distinct Called Numbers", ge=0)
    age_group: int = Field(alias="Age Group", ge=1, le=5)
    tariff_plan: int = Field(alias="Tariff Plan", ge=1, le=2)
    status: int = Field(alias="Status", ge=1, le=2)


class PredictResponse(BaseModel):
    label: Literal[0, 1]
    probability: float = Field(ge=0, le=1)
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str
    persistence: Literal["sql", "disabled"]
