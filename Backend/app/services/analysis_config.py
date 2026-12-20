from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal
import hashlib
import json

DomainType = Literal["general", "finance", "medical", "marketing", "sales"]

class AnalysisConfig(BaseModel):
    """
    Configuration for the analysis engine.
    Controls which analyses are run and their sensitivity thresholds.
    """
    # ─── Toggles ─────────────────────────────────────────────────────────────
    enable_correlation: bool = True
    enable_outliers: bool = True
    enable_time_series: bool = True
    enable_categorical: bool = True
    enable_text_analysis: bool = False  # Expensive/Slow defaults to False
    enable_feature_engineering_recs: bool = True
    enable_smart_schema: bool = True
    
    # ─── Thresholds ──────────────────────────────────────────────────────────
    correlation_strong_threshold: float = Field(0.7, ge=0, le=1)
    outlier_iqr_multiplier: float = Field(1.5, gt=0, allow_inf_nan=False)
    min_distinct_for_categorical: int = Field(2, ge=1)
    max_distinct_for_categorical: int = Field(50, ge=1)  # Max categories to analyze specifically
    
    # ─── Domain Context ──────────────────────────────────────────────────────
    domain: DomainType = "general"
    config_version: str = "1.0"

    def snapshot(self) -> dict:
        """Return an immutable, serialisable record of the configuration used."""
        values = self.model_dump(mode="json")
        fingerprint = hashlib.sha256(
            json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {"version": self.config_version, "fingerprint": fingerprint, "values": values}
    
    @classmethod
    def default(cls) -> "AnalysisConfig":
        return cls()

    @classmethod
    def for_domain(cls, domain: str = "general") -> "AnalysisConfig":
        """Factory method to get tuned configs for specific domains."""
        domain = domain.lower()
        
        if domain == "finance":
            return cls(
                domain="finance",
                enable_time_series=True,
                enable_outliers=True,
                outlier_iqr_multiplier=2.0,  # Finance data often has heavy tails, strict 1.5 flags too much
                correlation_strong_threshold=0.8, # Higher bar for correlation
            )
            
        elif domain == "medical":
            return cls(
                domain="medical",
                enable_outliers=True,
                outlier_iqr_multiplier=1.5,
                enable_text_analysis=True, # Notes are common
            )
            
        elif domain == "marketing":
            return cls(
                domain="marketing",
                enable_categorical=True,
                max_distinct_for_categorical=100, # Marketing often has many segments/campaigns
            )

        return cls(domain="sales" if domain == "sales" else "general")
