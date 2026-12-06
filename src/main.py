"""End-to-end calibration, out-of-sample evaluation, and regime-shock benchmark for Problem 2."""

from __future__ import annotations

import argparse
import time
from typing import Dict, List

import numpy as np

from src.domain import LiquidityTier
from src.market_gen import LabeledObservation, generate_market_dataset
from src.valuation import CONFIDENCE_LEVELS, IlliquidValuationEngine


def evaluate_predictions(
    engine: IlliquidValuationEngine,
    test_obs: List[LabeledObservation],
) -> Dict[str, object]:
    t0 = time.perf_counter()
    preds = [engine.predict(o.instrument, benchmark_yield=o.benchmark_yield) for o in test_obs]
    elapsed = time.perf_counter() - t0

    spread_errs = np.array([abs(p.point_spread_bps - o.true_spread_bps) for p, o in zip(preds, test_obs)])
    price_errs = np.array([abs(p.point_price - o.true_price) for p, o in zip(preds, test_obs)])

    coverage: Dict[int, float] = {}
    for lvl in CONFIDENCE_LEVELS:
        inside = [
            p.spread_intervals_bps[lvl][0] <= o.true_spread_bps <= p.spread_intervals_bps[lvl][1]
            for p, o in zip(preds, test_obs)
        ]
        coverage[lvl] = float(np.mean(inside))

    ece = float(np.mean([abs(coverage[lvl] - lvl / 100.0) for lvl in CONFIDENCE_LEVELS]))

    # Winkler interval score at 95% (alpha = 0.05)
    alpha = 0.05
    winkler_vals: List[float] = []
    for p, o in zip(preds, test_obs):
        lo, hi = p.spread_intervals_bps[95]
        width = hi - lo
        y = o.true_spread_bps
        if y < lo:
            winkler_vals.append(width + (2.0 / alpha) * (lo - y))
        elif y > hi:
            winkler_vals.append(width + (2.0 / alpha) * (y - hi))
        else:
            winkler_vals.append(width)

    tier_cov_95: Dict[str, float] = {}
    for tier in LiquidityTier:
        sub = [
            p.spread_intervals_bps[95][0] <= o.true_spread_bps <= p.spread_intervals_bps[95][1]
            for p, o in zip(preds, test_obs)
            if p.liquidity_tier == tier
        ]
        if sub:
            tier_cov_95[tier.value] = float(np.mean(sub))

    return {
        "n_test": len(test_obs),
        "inference_ms": round(elapsed * 1000.0, 2),
        "throughput_bonds_per_sec": round(len(test_obs) / max(elapsed, 1e-9), 1),
        "spread_mae_bps": round(float(np.mean(spread_errs)), 3),
        "spread_rmse_bps": round(float(np.sqrt(np.mean(spread_errs ** 2))), 3),
        "price_mae": round(float(np.mean(price_errs)), 4),
        "ece": round(ece, 4),
        "winkler_95_bps": round(float(np.mean(winkler_vals)), 2),
        "coverage": {str(k): round(v * 100.0, 2) for k, v in coverage.items()},
        "tier_cov_95": {k: round(v * 100.0, 2) for k, v in tier_cov_95.items()},
    }


def run_benchmark(n_instruments: int = 5000, seed: int = 42) -> Dict[str, object]:
    dataset = generate_market_dataset(n_instruments=n_instruments, seed=seed)
    n_train = int(0.45 * n_instruments)
    n_cal = int(0.25 * n_instruments)

    train_obs = dataset[:n_train]
    cal_obs = dataset[n_train : n_train + n_cal]
    test_obs = dataset[n_train + n_cal :]

    t_fit0 = time.perf_counter()
    engine = IlliquidValuationEngine().fit(train_obs).calibrate(cal_obs)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    oos_metrics = evaluate_predictions(engine, test_obs)
    shock_obs = generate_market_dataset(
        n_instruments=1000, seed=seed + 999, regime_shift_bps=35.0, vol_multiplier=1.35
    )
    shock_metrics = evaluate_predictions(engine, shock_obs)

    print("=" * 74)
    print("YUBI PROBLEM 2: ILLIQUID ASSET VALUATION & UNCERTAINTY CALIBRATION")
    print("=" * 74)
    print(f"Fit + Mondrian Conformal Calibration ({n_train}+{n_cal} bonds): {fit_ms:.2f} ms")
    print(
        f"OOS Inference ({oos_metrics['n_test']} bonds): {oos_metrics['inference_ms']} ms "
        f"({oos_metrics['throughput_bonds_per_sec']:.0f} bonds/sec)"
    )
    print(
        f"Accuracy -> Spread MAE: {oos_metrics['spread_mae_bps']} bps | "
        f"RMSE: {oos_metrics['spread_rmse_bps']} bps | Price MAE: {oos_metrics['price_mae']}"
    )
    print(
        f"Calibration -> ECE: {oos_metrics['ece']} | Winkler-95: {oos_metrics['winkler_95_bps']} bps"
    )
    print(f"Empirical Coverage (%): {oos_metrics['coverage']}")
    print(f"Mondrian 95% Tier Coverage (%): {oos_metrics['tier_cov_95']}")
    print(
        f"Regime Shock Stress (+35bps, 1.35x vol) -> 95% Coverage: "
        f"{shock_metrics['coverage']['95']}% | MAE: {shock_metrics['spread_mae_bps']} bps"
    )
    print("=" * 74)
    return {"fit_ms": round(fit_ms, 2), "oos": oos_metrics, "regime_shock": shock_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Problem 2 Illiquid Valuation Engine")
    parser.add_argument("--n-instruments", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(n_instruments=args.n_instruments, seed=args.seed)


if __name__ == "__main__":
    main()
