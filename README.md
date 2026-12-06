# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

Probabilistic valuation engine for non-actively traded corporate bonds and structured fixed-income instruments, combining a recency-weighted structural credit-spread curve, Bayesian precision-weighted shrinkage over stale trade prints, and Mondrian Split Conformal prediction intervals.

## Architectural Execution Flow

1. **Domain & Feature Representation ([`src/domain.py`](./src/domain.py)):** Models credit rating, seniority, sector, tenor, issue size, comparable liquidity density, staleness ($\Delta t$), and economic recovery floors.
2. **Dynamic Market & Regime Simulator ([`src/market_gen.py`](./src/market_gen.py)):** Generates out-of-sample credit instruments with latent random-walk spread drift, stale noisy prints, missing trades, and structural spread shocks.
3. **Bayesian + Mondrian Conformal Engine ([`src/valuation.py`](./src/valuation.py)):**
   - Fits a recency-weighted Ridge regression surface over non-linear rating curvature, log-tenor, issue size, seniority, and sector.
   - Performs precision-weighted Bayesian fusion between the structural prior and stale issuer prints ($\sigma_{\text{stale}}^2 = \sigma_{\text{obs}}^2 + \sigma_{\text{diff}}^2 \Delta t$), guaranteeing monotonic uncertainty growth with staleness.
   - Calibrates normalized residuals $r_i = |y_i - \hat{\mu}_i| / \hat{\sigma}_i$ stratified by `LiquidityTier` (Mondrian conformal groups) to emit strictly nested 50%–99% confidence intervals.
4. **Calibration & Diagnostics ([`src/main.py`](./src/main.py)):** Evaluates out-of-sample MAE/RMSE, Expected Calibration Error (ECE), Winkler interval score, per-tier coverage, and adversarial regime shocks.

## One-Command Execution Routine

```bash
python -m unittest discover -s tests -v && python -m src.main --n-instruments 5000
```

Or via `make` / Docker:

```bash
make test && make run
# or
docker build -t yubi-illiquid-valuation . && docker run --rm yubi-illiquid-valuation
```
