"""OrderRequest: what Desk extracts from one customer email (Challenge 3).

One email -> one OrderRequest -> one or more Requests, each with exactly one intent.
Multi-intent emails are a list of Requests (DECISIONS D10).
"""
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Intent = Literal["order", "status", "complaint", "return", "other"]
Urgency = Literal["low", "normal", "high"]
Unit = Literal["each", "pack", "box", "metre", "litre", "drum"]

SKU_RE = re.compile(r"MS-[A-Z]{3}-\d{4}")
ORDER_RE = re.compile(r"MS-\d{5}")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")      # unknown fields are an error, not ignored


class LineItem(Strict):
    sku: str | None = Field(
        description="Exact SKU only if it is written in the email (e.g. MS-VLV-0200). "
                    "Never infer or guess a SKU; use null otherwise.")
    description: str | None = Field(
        description="The product as the customer described it, when no SKU is written.")
    quantity: int | None = Field(
        description="Number of units as stated, converted from words ('a dozen' -> 12). "
                    "null if not stated.")
    unit: Unit | None = Field(
        description="Unit as stated, normalised to one of the allowed values. null if not stated.")

    @field_validator("sku")
    @classmethod
    def sku_format(cls, v: str | None) -> str | None:
        if v is not None and not SKU_RE.fullmatch(v):
            raise ValueError(f"sku must look like MS-ABC-1234, got {v!r}")
        return v

    @field_validator("quantity")
    @classmethod
    def positive(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("quantity must be positive")
        return v

    @model_validator(mode="after")
    def sku_or_description(self) -> "LineItem":
        if self.sku is None and not self.description:
            raise ValueError("a line item needs a sku or a description")
        return self


class Request(Strict):
    intent: Intent
    order_id: str | None = Field(
        description="Existing order this request refers to (e.g. MS-10422), if mentioned.")
    line_items: list[LineItem] = Field(
        description="Products involved in this request. Empty if none.")
    summary: str = Field(description="One sentence: what the customer wants in this request.")
    requested_date: date | None = Field(
        description="Date the customer needs this by, as YYYY-MM-DD, resolved relative to the "
                    "email's Date header. null if none given.")
    confidence: float = Field(description="Your confidence in this request's extraction, 0 to 1.")

    @field_validator("order_id")
    @classmethod
    def order_format(cls, v: str | None) -> str | None:
        if v is not None and not ORDER_RE.fullmatch(v):
            raise ValueError(f"order_id must look like MS-12345, got {v!r}")
        return v

    @field_validator("confidence")
    @classmethod
    def in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return v


class OrderRequest(Strict):
    customer: str | None = Field(
        description="Customer company name as written in the email or signature. null if unknown.")
    urgency: Urgency = Field(
        description="high: explicit urgency, a deadline within ~3 days, or operational impact; "
           "low: explicitly no rush; otherwise normal.")
    requests: list[Request] = Field(
        description="One entry per distinct thing the customer asks for, each with one intent.")

    @field_validator("requests")
    @classmethod
    def at_least_one(cls, v: list[Request]) -> list[Request]:
        if not v:
            raise ValueError("an email must contain at least one request")
        return v