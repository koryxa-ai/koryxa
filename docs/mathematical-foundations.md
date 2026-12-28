# Mathematical Foundations & References

This document states every core mathematical formulation implemented in **KORYXA**, together with numerical stability safeguards and verifiable academic references.

---

## 1. MERQALOR — Credit Structuring & Risk Quantification

### 1.1 Numerically Stable Constant Annuity

Given principal $C > 0$, annual nominal rate $R \in [0, 1]$, monthly rate $r = R / 12$, and maturity $n \in \mathbb{N}^*$:

$$P = \begin{cases} \dfrac{C}{n} & \text{if } r = 0 \\[10pt] C \cdot \dfrac{r (1 + g)}{g}, \quad g = \exp\!\big(n \ln(1 + r)\big) - 1 = \operatorname{expm1}\!\big(n \operatorname{log1p}(r)\big) & \text{if } r > 0 \end{cases}$$

Using `expm1(n * log1p(r))` prevents catastrophic cancellation for ultra-small rates (e.g., $R = 10^{-16}$). The amortization schedule reconciles cent-level rounding on the final installment so that $\sum_{t=1}^n \text{Principal}_t = C$ and $\text{Balance}_n = 0$.

### 1.2 Monotonic LTV, LGD, 12-Month PD & Expected Loss

- **Economically Monotonic LTV** (capped at $L_{\max} = 2.0$, with unsecured loans $V = 0$ assigned $L_{\max}$):
  $$\text{LTV}(C, V) = \begin{cases} L_{\max} & \text{if } V \le 0 \\ \min\!\left(L_{\max},\; \dfrac{C}{V}\right) & \text{if } V > 0 \end{cases}$$
- **Collateralized LGD** with unsecured baseline $\text{LGD}_0 \in [0, 1]$ and collateral haircut $h \in [0, 1]$:
  $$s = \min\!\left(1,\; \frac{V(1 - h)}{C}\right), \qquad \text{LGD} = \operatorname{clip}\!\big(\text{LGD}_0 (1 - 0.70\, s),\; 0.05,\; 1.0\big)$$
- **Illustrative Logistic 12-Month PD Scorecard**:
  $$\text{PD}_{12\text{m}} = \sigma\!\big(\beta_0 + \beta_{\text{DTI}}\,\text{DTI} + \beta_{\text{LTV}}\,\text{LTV} + \beta_{R}\,R\big), \qquad \sigma(x) = \frac{1}{1 + e^{-\operatorname{clip}(x, -35, 35)}}$$
- **Analytical 12-Month Expected Loss & Risk-Based Pricing**:
  $$\text{EL}_{12\text{m}} = \text{PD}_{12\text{m}} \cdot \text{LGD} \cdot \text{EAD}, \qquad R^* = c_{\text{fund}} + c_{\text{op}} + \frac{\text{EL}_{12\text{m}}}{\text{EAD}} + m_{\text{cap}}$$

### 1.3 PD Model Backtesting & Calibration

Given binary outcomes $y_i \in \{0, 1\}$ and predicted probabilities $p_i \in [0, 1]$ ($i = 1, \dots, N$):

- **Brier Score** (Brier, 1950): $\text{BS} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$.
- **ROC-AUC** (tie-aware Mann-Whitney $U$ rank-sum):
  $$\text{AUC} = \frac{\sum_{i: y_i = 1} \operatorname{rank}_{\text{avg}}(p_i) - \frac{N_1 (N_1 + 1)}{2}}{N_1 N_0}, \qquad \text{Gini} = 2\,\text{AUC} - 1$$
- **Kolmogorov-Smirnov Statistic**: $\text{KS} = \sup_t \big|F_1(t) - F_0(t)\big|$.
- **Tie-Preserving Calibration & Hosmer-Lemeshow** (Hosmer & Lemeshow, 1980): Observations are grouped by identical predicted probabilities before bin merging (ensuring strict invariance to row permutations). With $B$ bins of sizes $n_b$, mean predictions $\bar{p}_b$, and observed defaults $O_b$:
  $$\text{ECE} = \sum_{b=1}^B \frac{n_b}{N} \left|\bar{p}_b - \frac{O_b}{n_b}\right|, \qquad \chi^2_{\text{HL}} = \sum_{b:\, 0 < \bar{p}_b < 1} \frac{(O_b - n_b \bar{p}_b)^2}{n_b \bar{p}_b (1 - \bar{p}_b)} \sim \chi^2_{B_{\text{valid}} - 2}$$

### 1.4 Correlated Portfolio Credit Risk — One-Factor Gaussian Copula (Vasicek)

Following Vasicek (2002), for each borrower $i \in \{1, \dots, M\}$ with asset correlation $\rho \in [0, 0.99]$ and default threshold $d_i = \Phi^{-1}(\text{PD}_i)$:

$$A_{s,i} = \sqrt{\rho}\, Z_s + \sqrt{1 - \rho}\, \varepsilon_{s,i}, \qquad Z_s, \varepsilon_{s,i} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$$

$$L_s = \sum_{i=1}^M \mathbf{1}_{\{A_{s,i} < d_i\}} \cdot \text{LGD}_i \cdot \text{EAD}_i$$

- **Unexpected Loss**: $\text{UL} = \sqrt{\widehat{\operatorname{Var}}(L_s)}$ (sample standard deviation, `ddof=1`).
- **Discrete/Mixed-Distribution VaR & Rockafellar-Uryasev Expected Shortfall** (Rockafellar & Uryasev, 2000; Acerbi & Tasche, 2002):
  $$\text{VaR}_q = F_L^{-1}(q) \;\;(\text{`inverted\_cdf`}), \qquad \text{ES}_q = \text{VaR}_q + \frac{\mathbb{E}\!\big[(L - \text{VaR}_q)^+\big]}{1 - q}$$
  This identity holds **exactly** even when the loss distribution has point masses at $\text{VaR}_q$.
- **Economic Capital**: $\text{EC}_q = \max\!\big(0,\; \text{VaR}_q - \text{EL}_{\text{analytical}}\big)$.

---

## 2. VERA — Verified Quantitative Analytics

### 2.1 Peaks-Over-Threshold Extreme Value Theory (EVT / GPD)

By the Balkema-de Haan-Pickands theorem (Coles, 2001), exceedances $Y = X - u \mid X > u$ above a high threshold $u = F^{-1}(q_u)$ follow a Generalized Pareto Distribution $\text{GPD}(\xi, \beta)$ with CDF $G(y) = 1 - (1 + \xi y / \beta)^{-1/\xi}$ (and $1 - e^{-y/\beta}$ as $\xi \to 0$).

Enforcing $0.50 \le q_u < q < 1$ and empirical exceedance probability $p_u = N_u / N > 1 - q$:

$$\text{VaR}_q = \begin{cases} u + \beta \ln\!\left(\dfrac{p_u}{1 - q}\right) & |\xi| < 10^{-6} \\[10pt] u + \dfrac{\beta}{\xi}\left[\left(\dfrac{p_u}{1 - q}\right)^{\xi} - 1\right] & \text{otherwise} \end{cases}, \qquad \text{ES}_q = \frac{\text{VaR}_q + \beta - \xi u}{1 - \xi} \;\; (\xi < 1)$$

**Goodness-of-Fit Calibration**: Because $(\hat{\xi}, \hat{\beta})$ are estimated on the same exceedances tested by Kolmogorov-Smirnov $D_n$, the fitted CDF tracks the sample more closely than a pre-specified distribution, making classical asymptotic KS p-values overly conservative (inflated / too high; see SciPy's goodness-of-fit documentation). `Vera.evt_diagnostics()` calibrates `ks_p_value` via **parametric bootstrap** with per-replicate GPD re-estimation ($p_{\text{boot}} = (1 + \#\{D^{(b)} \ge D_{\text{obs}}\}) / (1 + B_{\text{valid}})$) and evaluates Mean Residual Life $e(u) = \mathbb{E}[X - u \mid X > u]$ and modified scale $\beta^*(u) = \beta(u) - \xi u$.

### 2.2 Bootstrap Confidence Intervals (Percentile & BCa)

Following Efron (1987), `Vera.bootstrap_ci()` computes bias-correction $z_0$ using the mid-rank tie convention (matching `scipy.stats.bootstrap`):

$$z_0 = \Phi^{-1}\!\left(\frac{\#(\theta^* < \hat{\theta}) + 0.5\,\#(\theta^* = \hat{\theta})}{B}\right)$$

and acceleration $a$ via leave-one-out jackknife (`exact` for $n \le 500$) or order-invariant stratified 100-block jackknife (`grouped_stratified` for $n > 500$):

$$a = \frac{\sum_j (\bar{\theta}_{(\cdot)} - \theta_{(j)})^3}{6\left(\sum_j (\bar{\theta}_{(\cdot)} - \theta_{(j)})^2\right)^{3/2}}$$

### 2.3 Discrete Transfer Entropy & Effective Transfer Entropy

Following Schreiber (2000), for tie-preserving discretized series $(X_t, Y_t)$ at lag $\ell \ge 1$:

$$T_{X \to Y}(\ell) = \sum_{y_t, y_{t-\ell}, x_{t-\ell}} p(y_t, y_{t-\ell}, x_{t-\ell}) \log_2 \frac{p(y_t \mid y_{t-\ell}, x_{t-\ell})}{p(y_t \mid y_{t-\ell})}$$

`Vera.transfer_entropy_test()` permutes $X_{t-\ell}$ while holding $(Y_t, Y_{t-\ell})$ fixed to compute Monte Carlo permutation p-values with finite-sample (+1) rank correction and **Marschinski-Kantz Effective Transfer Entropy** (Marschinski & Kantz, 2002):

$$\text{ETE}_{\text{raw}} = T_{\text{obs}} - \overline{T}_{\text{null}}, \qquad \text{ETE} = \max(0,\; \text{ETE}_{\text{raw}})$$

### 2.4 Multiple Testing (Benjamini-Hochberg FDR)

Following Benjamini & Hochberg (1995), sorted p-values $p_{(1)} \le \dots \le p_{(m)}$ yield adjusted values $q_{(i)} = \min\!\big(1,\; \min_{j \ge i} \frac{m}{j} p_{(j)}\big)$ with inclusive rejection rule $q_i \le \alpha$.

---

## 3. SANA — Statistical Drift & Canonical SHA-256 V2

- **Population Stability Index (PSI)** (Siddiqi, 2017):
  $$\text{PSI} = \sum_{b} (p_b - q_b) \ln\!\left(\frac{p_b}{q_b}\right)$$
  with reference quantile cutpoints (or a 3-way `< c, == c, > c` split for constant references) and $\epsilon = 10^{-6}$ floor. Combined with two-sample KS (numeric) or Total Variation Distance $\text{TVD} = \frac{1}{2}\sum_c |p_c - q_c|$ (categorical).
- **Canonical DataFrame Hashing Format V2 (`KORYXA_DF_HASH_V2`)**:
  - Prefix header `KORYXA_DF_HASH_V2\x00` + canonical JSON schema (`repr(col)`, `str(dtype)`, `shape`) + typed index encoding (`RangeIndex` compact triplet or typed items).
  - Per-column explicit `uint8` missingness mask (`na_mask`) distinguishing `None`/`NaN` from empty string `""`.
  - Native binary precision preserved per dtype: `bool` (`B:`), `uint64` (`U64:`), `int64` (`I64:`, preserving exact 64-bit integer IDs $> 2^{53}$), `float64` (`F64:`, normalizing `-0.0` to `+0.0`), dedicated `pd.StringDtype` (`STR:` with injective `\x1e`/`\x1f` escaping), and general `object` (`OBJ:` with exact Python type tag).

---

## 4. Bibliography

1. Acerbi, C., & Tasche, D. (2002). *On the coherence of expected shortfall*. Journal of Banking & Finance, 26(7), 1487–1503.
2. Benjamini, Y., & Hochberg, Y. (1995). *Controlling the false discovery rate: a practical and powerful approach to multiple testing*. JRSS-B, 57(1), 289–300.
3. Brier, G. W. (1950). *Verification of forecasts expressed in terms of probability*. Monthly Weather Review, 78(1), 1–3.
4. Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
5. Efron, B. (1987). *Better bootstrap confidence intervals*. JASA, 82(397), 171–185.
6. Hosmer, D. W., & Lemeshow, S. (1980). *Goodness of fit tests for the multiple logistic regression model*. Communications in Statistics — Theory and Methods, 9(10), 1043–1069.
7. Marschinski, R., & Kantz, H. (2002). *Analysing the information flow between financial time series*. European Physical Journal B, 30, 275–281.
8. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of conditional value-at-risk*. Journal of Risk, 2(3), 21–41.
9. Schreiber, T. (2000). *Measuring information transfer*. Physical Review Letters, 85(2), 461–464.
10. Siddiqi, N. (2017). *Intelligent Credit Scoring* (2nd ed.). Wiley.
11. Vasicek, O. (2002). *The distribution of loan portfolio value*. Risk, 15(12), 160–162.
