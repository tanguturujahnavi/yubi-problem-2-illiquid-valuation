"""Bayesian structural + comps spread inference with Mondrian Split Conformal calibration."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from src.domain import (
    IlliquidInstrument,
    LiquidityTier,
    Sector,
    Seniority,
    ValuationEstimate,
)
from src.market_gen import LabeledObservation, nelson_siegel_yield, spread_to_price

SECTORS = list(Sector)
SENIORITIES = list(Seniority)
CONFIDENCE_LEVELS = (50, 80, 90, 95, 99)


def featurize(inst: IlliquidInstrument) -> np.ndarray:
    """Build deterministic numerical feature vector for structural credit spread estimation."""
    notch = float(inst.rating_notch)
    feats = [
        1.0,
        notch,
        notch ** 1.45,
        math.log1p(max(inst.tenor_years, 0.0)),
        math.log10(max(inst.issue_size_cr, 1.0)),
        1.0 / max(1, inst.comparable_count),
    ]
    for sen in SENIORITIES[1:]:
        feats.append(1.0 if inst.seniority == sen else 0.0)
    for sec in SECTORS[1:]:
        feats.append(1.0 if inst.sector == sec else 0.0)
    return np.asarray(feats, dtype=np.float64)


class IlliquidValuationEngine:
    """Inference & uncertainty calibration engine for non-actively traded fixed income."""

    def __init__(
        self,
        ridge_alpha: float = 2.5,
        recency_halflife_days: float = 120.0,
        obs_noise_bps: float = 10.0,
        diffusion_bps_per_sqrt_day: float = 2.6,
        min_group_size: int = 20,
    ) -> None:
        self.ridge_alpha = ridge_alpha
        self.recency_halflife_days = recency_halflife_days
        self.obs_noise_bps = obs_noise_bps
        self.diffusion_bps_per_sqrt_day = diffusion_bps_per_sqrt_day
        self.min_group_size = min_group_size

        self._weights: np.ndarray | None = None
        self._cov_inv: np.ndarray | None = None
        self._base_noise_var: float = 100.0
        self._train_features: np.ndarray | None = None
        self._train_spreads: np.ndarray | None = None
        self._train_notches: np.ndarray | None = None
        self._global_quantiles: Dict[int, float] = {}
        self._tier_quantiles: Dict[LiquidityTier, Dict[int, float]] = {}

    def fit(self, train_obs: Sequence[LabeledObservation]) -> "IlliquidValuationEngine":
        """Fit recency-weighted Ridge structural spread surface and build comps reference index."""
        if not train_obs:
            raise ValueError("train_obs must be non-empty")

        x_mat = np.vstack([featurize(o.instrument) for o in train_obs])
        y_vec = np.asarray([o.true_spread_bps for o in train_obs], dtype=np.float64)
        recency_w = np.asarray(
            [math.exp(-o.instrument.staleness_days / self.recency_halflife_days) for o in train_obs],
            dtype=np.float64,
        )

        w_sqrt = np.sqrt(recency_w)[:, None]
        xw = x_mat * w_sqrt
        yw = y_vec * np.sqrt(recency_w)

        n_feats = x_mat.shape[1]
        reg = self.ridge_alpha * np.eye(n_feats, dtype=np.float64)
        reg[0, 0] = 1e-6  # Do not shrink intercept

        gram = xw.T @ xw + reg
        self._cov_inv = np.linalg.inv(gram)
        self._weights = self._cov_inv @ (xw.T @ yw)

        preds = x_mat @ self._weights
        resids = y_vec - preds
        self._base_noise_var = float(np.average(resids ** 2, weights=recency_w))

        self._train_features = x_mat
        self._train_spreads = y_vec
        self._train_notches = np.asarray([o.instrument.rating_notch for o in train_obs], dtype=np.float64)
        return self

    def _prior_estimate(self, inst: IlliquidInstrument) -> Tuple[float, float]:
        if self._weights is None or self._cov_inv is None:
            raise RuntimeError("Engine must be fit before calling _prior_estimate")

        x = featurize(inst)
        mu_ridge = float(x @ self._weights)

        # Blend with similarity-weighted k-NN comps anchor when comparables exist
        if self._train_features is not None and self._train_spreads is not None and inst.comparable_count > 0:
            notch_mask = np.abs(self._train_notches - inst.rating_notch) <= 1.5
            cand_x = self._train_features[notch_mask] if np.any(notch_mask) else self._train_features
            cand_y = self._train_spreads[notch_mask] if np.any(notch_mask) else self._train_spreads
            dists = np.linalg.norm(cand_x[:, 1:6] - x[1:6], axis=1)
            k = min(max(3, inst.comparable_count), len(dists))
            top_idx = np.argpartition(dists, k - 1)[:k]
            sim_w = np.exp(-dists[top_idx])
            sim_w /= np.maximum(np.sum(sim_w), 1e-12)
            mu_comps = float(np.sum(sim_w * cand_y[top_idx]))
            comp_blend = min(0.35, 0.04 * inst.comparable_count)
            mu_prior = (1.0 - comp_blend) * mu_ridge + comp_blend * mu_comps
        else:
            mu_prior = mu_ridge

        epistemic_var = self._base_noise_var * (1.0 + float(x @ self._cov_inv @ x))
        scarcity_mult = 1.0 + 4.0 / (inst.comparable_count + 1.0)
        rating_scale = 1.0 + 0.08 * (inst.rating_notch ** 1.2)
        prior_std = math.sqrt(max(25.0, epistemic_var * scarcity_mult * rating_scale))
        return mu_prior, prior_std

    def _bayesian_fusion(self, inst: IlliquidInstrument) -> Tuple[float, float, float]:
        """Fuse structural prior with stale issuer trade print via conjugate Gaussian precision."""
        mu_prior, sigma_prior = self._prior_estimate(inst)
        tau_prior = 1.0 / (sigma_prior ** 2)

        if inst.last_observed_spread_bps is None:
            return max(5.0, mu_prior), sigma_prior, 0.0

        stale_var = (
            (self.obs_noise_bps + 0.5 * inst.rating_notch) ** 2
            + ((self.diffusion_bps_per_sqrt_day + 0.2 * inst.rating_notch) ** 2)
            * max(inst.staleness_days, 0.0)
        )
        tau_stale = 1.0 / stale_var
        total_tau = tau_prior + tau_stale
        mu_post = (tau_prior * mu_prior + tau_stale * inst.last_observed_spread_bps) / total_tau
        sigma_post = math.sqrt(1.0 / total_tau)
        stale_weight = tau_stale / total_tau
        return max(5.0, mu_post), sigma_post, stale_weight

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 2.0
        rank = math.ceil((n + 1) * (1.0 - alpha))
        rank = min(max(rank, 1), n)
        sorted_s = np.sort(scores)
        return float(sorted_s[rank - 1])

    def calibrate(self, cal_obs: Sequence[LabeledObservation]) -> "IlliquidValuationEngine":
        """Calibrate Mondrian Split Conformal quantiles stratified by LiquidityTier."""
        if not cal_obs:
            raise ValueError("cal_obs must be non-empty")

        all_scores: List[float] = []
        tier_scores: Dict[LiquidityTier, List[float]] = {t: [] for t in LiquidityTier}

        for obs in cal_obs:
            mu_post, sigma_post, _ = self._bayesian_fusion(obs.instrument)
            score = abs(obs.true_spread_bps - mu_post) / max(sigma_post, 1e-6)
            all_scores.append(score)
            tier_scores[obs.instrument.liquidity_tier].append(score)

        global_arr = np.asarray(all_scores, dtype=np.float64)
        self._global_quantiles = {}
        prev_q = 0.0
        for level in CONFIDENCE_LEVELS:
            alpha = 1.0 - level / 100.0
            q = max(prev_q, self._conformal_quantile(global_arr, alpha))
            self._global_quantiles[level] = q
            prev_q = q

        self._tier_quantiles = {}
        for tier, scores in tier_scores.items():
            if len(scores) < self.min_group_size:
                self._tier_quantiles[tier] = dict(self._global_quantiles)
                continue
            arr = np.asarray(scores, dtype=np.float64)
            t_q: Dict[int, float] = {}
            prev = 0.0
            for level in CONFIDENCE_LEVELS:
                alpha = 1.0 - level / 100.0
                q = max(prev, self._conformal_quantile(arr, alpha))
                t_q[level] = q
                prev = q
            self._tier_quantiles[tier] = t_q
        return self

    def predict(
        self,
        inst: IlliquidInstrument,
        benchmark_yield: float | None = None,
    ) -> ValuationEstimate:
        """Emit calibrated point spread/price and strictly nested confidence intervals."""
        rf = benchmark_yield if benchmark_yield is not None else nelson_siegel_yield(inst.tenor_years)
        mu_post, sigma_post, stale_w = self._bayesian_fusion(inst)
        tier = inst.liquidity_tier
        q_map = self._tier_quantiles.get(tier, self._global_quantiles)

        spread_intervals: Dict[int, Tuple[float, float]] = {}
        price_intervals: Dict[int, Tuple[float, float]] = {}
        for level in CONFIDENCE_LEVELS:
            q = q_map.get(level, 1.96)
            half_w = q * sigma_post
            lo_s = max(0.0, mu_post - half_w)
            hi_s = mu_post + half_w
            spread_intervals[level] = (lo_s, hi_s)

            # Higher credit spread => lower price; keep (lo_price, hi_price) ordered
            p_lo = spread_to_price(
                inst.tenor_years, inst.coupon_rate, rf, hi_s, inst.recovery_floor_price
            )
            p_hi = spread_to_price(
                inst.tenor_years, inst.coupon_rate, rf, lo_s, inst.recovery_floor_price
            )
            price_intervals[level] = (min(p_lo, p_hi), max(p_lo, p_hi))

        point_price = spread_to_price(
            inst.tenor_years, inst.coupon_rate, rf, mu_post, inst.recovery_floor_price
        )
        return ValuationEstimate(
            instrument_id=inst.instrument_id,
            liquidity_tier=tier,
            benchmark_yield=rf,
            point_spread_bps=mu_post,
            posterior_std_bps=sigma_post,
            stale_print_weight=stale_w,
            point_price=point_price,
            spread_intervals_bps=spread_intervals,
            price_intervals=price_intervals,
        )

    def predict_batch(self, instruments: Iterable[IlliquidInstrument]) -> List[ValuationEstimate]:
        return [self.predict(inst) for inst in instruments]
