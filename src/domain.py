"""Domain models for illiquid fixed-income valuation and calibrated uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple


class Sector(str, Enum):
    FINANCIALS = "FINANCIALS"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    MANUFACTURING = "MANUFACTURING"
    UTILITIES = "UTILITIES"
    NBFC = "NBFC"
    REAL_ESTATE = "REAL_ESTATE"


class Seniority(str, Enum):
    SENIOR_SECURED = "SENIOR_SECURED"
    SENIOR_UNSECURED = "SENIOR_UNSECURED"
    SUBORDINATED = "SUBORDINATED"


class LiquidityTier(str, Enum):
    LIQUID = "LIQUID"
    SEMI_LIQUID = "SEMI_LIQUID"
    ILLIQUID = "ILLIQUID"
    DISTRESSED_STALE = "DISTRESSED_STALE"


RATING_NOTCH_MAP: Dict[str, int] = {
    "AAA": 1,
    "AA+": 2,
    "AA": 3,
    "AA-": 4,
    "A+": 5,
    "A": 6,
    "A-": 7,
    "BBB+": 8,
    "BBB": 9,
    "BBB-": 10,
    "BB+": 11,
    "BB": 12,
    "B": 14,
}


@dataclass(frozen=True)
class IlliquidInstrument:
    """Metadata and observable state for a non-actively traded fixed-income bond."""

    instrument_id: str
    rating: str
    sector: Sector
    seniority: Seniority
    tenor_years: float
    coupon_rate: float
    issue_size_cr: float
    comparable_count: int
    staleness_days: float
    last_observed_spread_bps: float | None
    recovery_floor_price: float = 25.0

    @property
    def rating_notch(self) -> int:
        return RATING_NOTCH_MAP.get(self.rating, 9)

    @property
    def liquidity_tier(self) -> LiquidityTier:
        if self.rating_notch >= 11 or self.staleness_days > 90.0:
            return LiquidityTier.DISTRESSED_STALE
        if self.staleness_days <= 7.0 and self.comparable_count >= 8:
            return LiquidityTier.LIQUID
        if self.staleness_days <= 35.0 and self.comparable_count >= 4:
            return LiquidityTier.SEMI_LIQUID
        return LiquidityTier.ILLIQUID


@dataclass(frozen=True)
class ValuationEstimate:
    """Calibrated spread and price estimate with strictly nested conformal intervals."""

    instrument_id: str
    liquidity_tier: LiquidityTier
    benchmark_yield: float
    point_spread_bps: float
    posterior_std_bps: float
    stale_print_weight: float
    point_price: float
    spread_intervals_bps: Dict[int, Tuple[float, float]]
    price_intervals: Dict[int, Tuple[float, float]]
