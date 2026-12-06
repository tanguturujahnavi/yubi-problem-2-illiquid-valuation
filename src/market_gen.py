"""Dynamic out-of-sample market generator with latent spread drift and regime shocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.domain import (
    RATING_NOTCH_MAP,
    IlliquidInstrument,
    Sector,
    Seniority,
)

SECTORS = list(Sector)
SENIORITIES = list(Seniority)
RATINGS = list(RATING_NOTCH_MAP.keys())


@dataclass(frozen=True)
class LabeledObservation:
    instrument: IlliquidInstrument
    true_spread_bps: float
    true_price: float
    benchmark_yield: float


def nelson_siegel_yield(
    tenor: float,
    beta0: float = 0.0725,
    beta1: float = -0.014,
    beta2: float = 0.008,
    tau: float = 2.2,
) -> float:
    """Parametric sovereign benchmark yield curve."""
    t = max(tenor, 0.05)
    x = t / tau
    factor1 = (1.0 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    return float(beta0 + beta1 * factor1 + beta2 * factor2)


def spread_to_price(
    tenor: float,
    coupon_rate: float,
    benchmark_yield: float,
    spread_bps: float,
    recovery_floor: float = 25.0,
) -> float:
    """Semi-annual bullet bond present value from benchmark yield + credit spread."""
    y = max(-0.02, benchmark_yield + spread_bps / 10_000.0)
    n_periods = max(1, int(round(tenor * 2)))
    c = 100.0 * coupon_rate / 2.0
    r = y / 2.0
    pv = sum(c / ((1.0 + r) ** k) for k in range(1, n_periods + 1))
    pv += 100.0 / ((1.0 + r) ** n_periods)
    return max(recovery_floor, float(pv))


def _structural_true_spread(
    rating_notch: int,
    sector: Sector,
    seniority: Seniority,
    tenor: float,
    issue_size_cr: float,
    comp_count: int,
) -> float:
    sector_prem = {
        Sector.UTILITIES: -8.0,
        Sector.FINANCIALS: 5.0,
        Sector.MANUFACTURING: 18.0,
        Sector.INFRASTRUCTURE: 26.0,
        Sector.NBFC: 42.0,
        Sector.REAL_ESTATE: 75.0,
    }[sector]
    sen_prem = {
        Seniority.SENIOR_SECURED: 0.0,
        Seniority.SENIOR_UNSECURED: 22.0,
        Seniority.SUBORDINATED: 68.0,
    }[seniority]
    size_liq = -12.0 * np.log10(max(issue_size_cr, 25.0) / 250.0)
    comp_liq = 18.0 / max(1, comp_count)
    rating_curve = 14.0 * (rating_notch ** 1.48)
    tenor_term = 16.0 * np.log1p(tenor)
    return float(25.0 + rating_curve + sector_prem + sen_prem + tenor_term + size_liq + comp_liq)


def generate_market_dataset(
    n_instruments: int,
    seed: int = 42,
    regime_shift_bps: float = 0.0,
    vol_multiplier: float = 1.0,
) -> List[LabeledObservation]:
    """Generate synthetic non-actively traded fixed-income instruments with latent true spreads."""
    rng = np.random.default_rng(seed)
    observations: List[LabeledObservation] = []

    rating_probs = np.array([0.08, 0.10, 0.14, 0.13, 0.12, 0.11, 0.09, 0.08, 0.06, 0.04, 0.025, 0.015, 0.01])
    rating_probs /= rating_probs.sum()

    for idx in range(n_instruments):
        rating = str(rng.choice(RATINGS, p=rating_probs))
        notch = RATING_NOTCH_MAP[rating]
        sector = SECTORS[int(rng.integers(0, len(SECTORS)))]
        seniority = SENIORITIES[int(rng.choice(len(SENIORITIES), p=[0.45, 0.40, 0.15]))]
        tenor = float(np.round(rng.uniform(0.75, 12.0), 2))
        issue_size = float(np.round(rng.lognormal(mean=5.6, sigma=0.85), 1))

        # Lower ratings & smaller issues are more likely to be stale and sparse
        base_stale = rng.exponential(scale=12.0 + 4.5 * notch)
        staleness = float(np.round(min(240.0, base_stale), 1))
        comp_count = int(max(0, rng.poisson(lam=max(0.8, 9.5 - 0.55 * notch))))

        rf = nelson_siegel_yield(tenor)
        mu_struct = _structural_true_spread(notch, sector, seniority, tenor, issue_size, comp_count)

        # Idiosyncratic issuer credit factor (persistent across stale trade and valuation date)
        idio_sigma = (8.0 + 1.8 * notch + (12.0 if comp_count <= 2 else 0.0)) * vol_multiplier
        issuer_idio = float(rng.normal(0.0, idio_sigma))

        # Historical stale trade print observed staleness_days ago
        has_prior_trade = rng.random() > (0.12 if notch >= 10 else 0.05)
        if has_prior_trade:
            drift_sigma = (1.6 + 0.25 * notch) * vol_multiplier
            latent_drift = float(rng.normal(0.0, drift_sigma * np.sqrt(max(staleness, 0.5))))
            print_noise = float(rng.normal(0.0, 4.0 + 0.6 * notch))
            old_spread = max(10.0, mu_struct + issuer_idio + print_noise)
            true_spread = max(10.0, mu_struct + issuer_idio + latent_drift + regime_shift_bps)
        else:
            old_spread = None
            latent_drift = float(rng.normal(0.0, (10.0 + 1.5 * notch) * vol_multiplier))
            true_spread = max(10.0, mu_struct + issuer_idio + latent_drift + regime_shift_bps)

        coupon = float(np.round(rf + mu_struct / 10_000.0, 4))
        recovery_floor = 20.0 if seniority == Seniority.SUBORDINATED else 30.0
        true_price = spread_to_price(tenor, coupon, rf, true_spread, recovery_floor=recovery_floor)

        inst = IlliquidInstrument(
            instrument_id=f"ILLIQ-{idx:05d}",
            rating=rating,
            sector=sector,
            seniority=seniority,
            tenor_years=tenor,
            coupon_rate=coupon,
            issue_size_cr=issue_size,
            comparable_count=comp_count,
            staleness_days=staleness,
            last_observed_spread_bps=round(old_spread, 3) if old_spread is not None else None,
            recovery_floor_price=recovery_floor,
        )
        observations.append(
            LabeledObservation(
                instrument=inst,
                true_spread_bps=true_spread,
                true_price=true_price,
                benchmark_yield=rf,
            )
        )

    return observations
