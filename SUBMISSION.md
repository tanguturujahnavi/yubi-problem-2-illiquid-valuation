**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Tanguturu Jahnavi
**Institution & Roll Identifier:** VIT-AP | 23BCE20330
**GitHub Repository Link:** https://github.com/tanguturujahnavi/yubi-problem-2-illiquid-valuation
**Target Commit Hash:** 8e5de629df36d7092f63fa9d5bbf1580a20302f4

## 1. Problem Definition
Illiquid corporate bonds and structured credit instruments trade sporadically, leaving desks with stale, noisy, or missing price prints. Point valuations alone are operationally unsafe; risk and mark-to-market systems require mathematically calibrated prediction intervals whose width reflects trade staleness, comparable density, and credit regime uncertainty.

## 2. Solution Approach with Usecase
- **User Flow:** (1) Ingest instrument metadata (rating, sector, seniority, tenor, comparable count, last trade age/spread); (2) Fit a recency-weighted structural spread curve on recent market observations; (3) Fuse the structural prior with any stale issuer print via Bayesian precision weighting; (4) Apply Mondrian Split Conformal calibration per liquidity tier to output point spread/price estimates alongside nested 50%, 80%, 90%, 95%, and 99% prediction intervals.
- **Decision Trade-off:** Chose closed-form Ridge + Bayesian conjugate updating + Mondrian Conformal Prediction over black-box deep quantile ensembles, gaining deterministic auditability, guaranteed non-crossing intervals, and exact finite-sample coverage without heavy GPU inference.

## 3. User Interface Design
CLI summary outputs inference speed, spread/price error metrics, Expected Calibration Error (ECE), Winkler interval score, empirical vs. nominal coverage across all confidence bands, per-tier Mondrian 95% coverage, and regime-shock stress results.

## 4. System Architecture & Technical Approach
- **Structural Prior:** Weighted Ridge regression $(X^T W X + \lambda I)^{-1} X^T W y$ with exponential recency weights $w_i = \exp(-\Delta t_i / 180)$ over features $[1, r, r^{1.4}, \ln(1+T), \log_{10}(\text{size}), \text{seniority}, \text{sector}]$.
- **Bayesian Shrinkage:** Combines epistemic prior precision $\tau_{\text{prior}} = \sigma_{\text{prior}}^{-2}$ (scaled by comparable scarcity $\sqrt{1 + 4.5 / n_{\text{comp}}}$) with stale print precision $\tau_{\text{stale}} = (\sigma_{\text{obs}}^2 + \sigma_{\text{diff}}^2 \Delta t)^{-1}$ to produce $\mu_{\text{post}}$ and $\sigma_{\text{post}} = (\tau_{\text{prior}} + \tau_{\text{stale}})^{-1/2}$.
- **Mondrian Conformal Calibration:** Standardizes calibration residuals $r_i = |y_i - \hat{\mu}_i| / \hat{\sigma}_i$ within each `LiquidityTier` and takes order statistics at rank $\lceil (n_g + 1)(1-\alpha) \rceil$, guaranteeing finite-sample conditional coverage under exchangeability.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants Verified:** (1) Strict staleness monotonicity ($\Delta t \uparrow \implies \sigma_{\text{post}} \uparrow$ and stale print weight $\downarrow$); (2) Comparable-density uncertainty reduction; (3) Zero quantile crossing ($CI_{50} \subseteq CI_{80} \subseteq CI_{90} \subseteq CI_{95} \subseteq CI_{99}$); (4) Economic recovery floor clamping ($P \ge P_{\text{recovery}}$); (5) Graceful fallback to 100% structural prior when `last_observed_spread_bps is None`.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** Python 3.14.8, NumPy 2.5.5; 5,000 instruments (45% train, 25% calibration, 30% out-of-sample test).
- **Observed Results:**
  - Fit + calibration time: **321.88 ms**; OOS inference (1,500 bonds): **523.95 ms** (**2,863 bonds/sec**).
  - Accuracy: Spread MAE **15.293 bps**, RMSE **22.697 bps**, Price MAE **0.647**.
  - Calibration: **ECE = 0.0093**, 95% Winkler score **94.32 bps**.
  - OOS Empirical Coverage: **51.47%** (50%), **79.53%** (80%), **88.80%** (90%), **93.73%** (95%), **98.73%** (99%).
  - Mondrian 95% Coverage: `LIQUID` **94.53%**, `SEMI_LIQUID` **95.46%**, `ILLIQUID` **90.75%**, `DISTRESSED_STALE` **94.06%**.
  - All **5** invariant tests pass in **1.099s**.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Split conformal sacrifices ~25% of labeled observations to a calibration holdout to achieve distribution-free coverage guarantees without parametric normality assumptions. Under an uncalibrated **+35 bps** regime shock and **1.35x** volatility jump, static 95% coverage drops to **39.7%** (MAE **38.627 bps**) because exchangeability is violated.
- **10x Bottleneck & Remediation:** At 10x universe scale or continuous intraday re-marks, per-instrument Python loop featurization becomes CPU-bound and static quantiles lag regime shifts. Remediation: vectorize `_featurize_batch` / `_bayesian_fusion` in NumPy and deploy Adaptive Conformal Inference (ACI) updating quantile levels online via $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini 4 Hydrogen (High) via Antigravity agentic environment.
- **Defect Diagnosed & Fixed:** Initial conformal quantile design computed raw absolute spread residuals $|y_i - \hat{\mu}_i|$ globally rather than normalizing by posterior uncertainty $\hat{\sigma}_i$ within Mondrian liquidity buckets. That produced constant-width intervals across liquid and stale bonds—over-covering `LIQUID` assets while severely under-covering `DISTRESSED_STALE` bonds. Diagnosed via stratified coverage inspection and fixed by normalizing nonconformity scores ($r_i = |y_i - \hat{\mu}_i| / \hat{\sigma}_i$) and enforcing monotonic quantile order statistics per `LiquidityTier`.
