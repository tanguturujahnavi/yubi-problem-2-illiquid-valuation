"""Unit, edge-case, and mathematical invariant tests for Problem 2."""

from __future__ import annotations

import unittest

from src.domain import IlliquidInstrument, Sector, Seniority
from src.market_gen import generate_market_dataset
from src.valuation import CONFIDENCE_LEVELS, IlliquidValuationEngine


class TestIlliquidValuationInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = generate_market_dataset(n_instruments=3000, seed=101)
        cls.train = data[:1350]
        cls.cal = data[1350:2100]
        cls.test = data[2100:]
        cls.engine = IlliquidValuationEngine().fit(cls.train).calibrate(cls.cal)

    def test_interval_nesting_and_price_spread_duality(self) -> None:
        for obs in self.test[:100]:
            est = self.engine.predict(obs.instrument, benchmark_yield=obs.benchmark_yield)
            # Zero quantile crossing across confidence levels
            for i in range(len(CONFIDENCE_LEVELS) - 1):
                lo_c, hi_c = CONFIDENCE_LEVELS[i], CONFIDENCE_LEVELS[i + 1]
                s_lo_in, s_hi_in = est.spread_intervals_bps[lo_c]
                s_lo_out, s_hi_out = est.spread_intervals_bps[hi_c]
                self.assertGreaterEqual(s_lo_in, s_lo_out - 1e-9)
                self.assertLessEqual(s_hi_in, s_hi_out + 1e-9)

                p_lo_in, p_hi_in = est.price_intervals[lo_c]
                p_lo_out, p_hi_out = est.price_intervals[hi_c]
                self.assertGreaterEqual(p_lo_in, p_lo_out - 1e-9)
                self.assertLessEqual(p_hi_in, p_hi_out + 1e-9)

            # Economic recovery floor invariant
            self.assertGreaterEqual(est.point_price, obs.instrument.recovery_floor_price)
            self.assertGreaterEqual(est.price_intervals[99][0], obs.instrument.recovery_floor_price)

    def test_staleness_monotonicity_invariant(self) -> None:
        # As staleness grows, posterior uncertainty strictly increases and stale print weight decreases
        stds = []
        weights = []
        for stale in (0.5, 5.0, 25.0, 90.0, 360.0):
            inst = IlliquidInstrument(
                instrument_id=f"STALE-{stale}",
                rating="A",
                sector=Sector.MANUFACTURING,
                seniority=Seniority.SENIOR_UNSECURED,
                tenor_years=5.0,
                coupon_rate=0.082,
                issue_size_cr=300.0,
                comparable_count=5,
                staleness_days=stale,
                last_observed_spread_bps=185.0,
            )
            est = self.engine.predict(inst)
            stds.append(est.posterior_std_bps)
            weights.append(est.stale_print_weight)

        for i in range(len(stds) - 1):
            self.assertLess(stds[i], stds[i + 1])
            self.assertGreater(weights[i], weights[i + 1])

    def test_comparable_scarcity_increases_uncertainty(self) -> None:
        base = dict(
            instrument_id="COMP",
            rating="BBB+",
            sector=Sector.INFRASTRUCTURE,
            seniority=Seniority.SENIOR_SECURED,
            tenor_years=6.0,
            coupon_rate=0.089,
            issue_size_cr=200.0,
            staleness_days=20.0,
            last_observed_spread_bps=None,
        )
        sparse = self.engine.predict(IlliquidInstrument(comparable_count=0, **base))
        dense = self.engine.predict(IlliquidInstrument(comparable_count=12, **base))
        self.assertGreater(sparse.posterior_std_bps, dense.posterior_std_bps)
        self.assertEqual(sparse.stale_print_weight, 0.0)

    def test_missing_print_graceful_prior_fallback(self) -> None:
        inst = IlliquidInstrument(
            instrument_id="NO-PRINT",
            rating="AA",
            sector=Sector.UTILITIES,
            seniority=Seniority.SENIOR_SECURED,
            tenor_years=4.5,
            coupon_rate=0.075,
            issue_size_cr=500.0,
            comparable_count=6,
            staleness_days=180.0,
            last_observed_spread_bps=None,
        )
        est = self.engine.predict(inst)
        self.assertEqual(est.stale_print_weight, 0.0)
        self.assertGreater(est.point_spread_bps, 0.0)
        self.assertGreater(est.point_price, 50.0)

    def test_out_of_sample_conformal_coverage_guarantee(self) -> None:
        preds = [self.engine.predict(o.instrument, benchmark_yield=o.benchmark_yield) for o in self.test]
        cov_95 = sum(
            1
            for p, o in zip(preds, self.test)
            if p.spread_intervals_bps[95][0] <= o.true_spread_bps <= p.spread_intervals_bps[95][1]
        ) / len(self.test)
        cov_80 = sum(
            1
            for p, o in zip(preds, self.test)
            if p.spread_intervals_bps[80][0] <= o.true_spread_bps <= p.spread_intervals_bps[80][1]
        ) / len(self.test)
        self.assertGreaterEqual(cov_95, 0.92)
        self.assertLessEqual(cov_95, 0.985)
        self.assertGreaterEqual(cov_80, 0.75)
        self.assertLessEqual(cov_80, 0.86)


if __name__ == "__main__":
    unittest.main()
