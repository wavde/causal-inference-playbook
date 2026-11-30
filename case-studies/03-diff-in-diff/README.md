# Case Study 03: Difference-in-Differences

**Method:** Two-way fixed-effects DiD + event-study with parallel-trends test.
**Question:** *We rolled out a feature to some markets but not others. How much did it lift our north-star metric, and can I trust the estimate?*

![hero](docs/hero.png)

## TL;DR

On a simulated 30-country × 20-month panel (10 treated countries, true ATT = +2 minutes/DAU), the two-way-FE DiD recovers ATT within ±0.5 with cluster-robust SE. The event study shows pre-treatment leads that are not jointly different from 0 (parallel-trends F-test p = 0.44) and post-treatment lags averaging +2.44 (range +1.85 to +3.00). When parallel trends are deliberately broken, the same estimator returns an inflated effect *and* the leads test correctly rejects.

## Business framing

DiD is the workhorse of "we couldn't randomize but we have a clean before/after × treated/control structure" analyses:

- A feature rollout to half the regions (compliance, latency, geo-targeted A/B)
- A pricing experiment that can't be done at the user level
- A platform policy change that hits some sellers but not others
- A new product surface that's region-locked at launch

The key assumption is **parallel trends**: in the absence of treatment, the outcome in treated and control units would have evolved on parallel paths. You can't prove this, but you can put it under stress with leads and pre-trend tests.

## Method

### Two-way fixed effects

$$Y_{it} = \alpha_i + \gamma_t + \tau\,(\text{Treated}_i \times \text{Post}_t) + \varepsilon_{it}$$

The coefficient $\hat\tau$ is the ATT, identified under parallel trends (and no-anticipation). Standard errors are **clustered by unit**. Failing to cluster is the most common DiD inference mistake (Bertrand-Duflo-Mullainathan 2004).

### Event study

To probe parallel trends and dynamic effects:

$$Y_{it} = \alpha_i + \gamma_t + \sum_{k \neq -1} \tau_k \cdot (\text{Treated}_i \times \mathbb{1}[t - T_0 = k]) + \varepsilon_{it}$$

- $\tau_k$ for $k < -1$ ("leads"): should be ~0 if parallel trends hold. Joint F-test reported as `parallel_trends_pvalue`.
- $\tau_k$ for $k \geq 0$ ("lags"): dynamic ATT path. Lets you see ramp-up, novelty effects, or fade-out.
- $k = -1$ is the omitted base period.

### Caveat on staggered treatment

With **staggered** treatment timing (different units treated at different times), TWFE silently weights some 2x2 contrasts negatively and can produce biased estimates even under parallel trends. See Goodman-Bacon (2021), de Chaisemartin & D'Haultfœuille (2020), and Sun & Abraham (2021).

This case study now ships a simplified Callaway-Sant'Anna (2021)-style estimator for staggered panels, described in the next section.

### Staggered adoption: Callaway-Sant'Anna (CS), simplified

When different units are treated in different periods *and* treatment effects are heterogeneous across cohorts, the standard 2x2 DiD above is biased. CS sidesteps this by computing a **group-time average treatment effect** $ATT(g, t)$ for every (cohort, period) cell and then aggregating:

$$ATT(g, t) = \mathbb{E}[Y_t - Y_{g-1} \mid G = g] - \mathbb{E}[Y_t - Y_{g-1} \mid \text{never treated}]$$

Each $ATT(g, t)$ is a clean 2x2 DiD: treated cohort $g$ vs never-treated, with baseline $g-1$. No already-treated unit ever serves as a control for a later-treated unit, so there are no forbidden comparisons. Inference comes from a **unit cluster bootstrap** (`n_bootstrap=500` by default).

> **Scope.** This is the *unconditional, never-treated* version of CS. It does **not** implement the not-yet-treated control group, covariate conditioning (doubly-robust / IPW), or analytical influence-function standard errors that the full Callaway-Sant'Anna method and the `did` R package provide. It captures the core idea (clean group-time 2x2 contrasts that avoid TWFE's forbidden comparisons), not the complete estimator.

```python
from did import cs_staggered_att
from did_simulate import simulate_staggered_panel

panel = simulate_staggered_panel(
    cohort_sizes={4: 30, 8: 30, 12: 30},   # three cohorts, treated at t=4, 8, 12
    n_never_treated=30,
    cohort_effects={4: 1.0, 8: 3.0, 12: 5.0},   # heterogeneous effects
    dynamic_slope=0.5,                          # + 0.5 per period since treatment
    seed=0,
)
cs = cs_staggered_att(panel, n_bootstrap=500)
print(cs.event_study)      # dynamic effects by relative time (e = t - g)
print(cs.overall_att)      # equal-weighted ATT across (g, t) cells
```

On this DGP the effect grows 0.5 per period, so each cohort's true average post-treatment effect is 4.75, 5.75 and 6.75, and the true equal-weighted ATT across (g, t) cells is 5.53. TWFE DiD returns 4.50, about 1.0 below the truth, because of the negative-weight problem. CS returns cohort averages of 4.99, 6.20 and 6.90 (each within 0.5 of the truth) and an overall ATT of 5.82, 95% CI [5.55, 6.09]; on this seed the bootstrap CI narrowly misses 5.53. Unit tests in `tests/test_did.py` pin down two things: CS recovers each cohort's effect (1.0, 3.0, 5.0) within ±0.7 on a static-effect panel, and TWFE and CS differ by more than 0.5 on this panel.

## How to reproduce

```bash
cd case-studies/03-diff-in-diff
python src/run.py
```

Expected output (seed=0):

```
Panel: 30 units x 20 periods  (treated=10)

--- 2x2 DiD ---
DiD(ATT=+2.078, SE=0.236, 95% CI [+1.615, +2.541], p=0.0000, n_obs=600, n_units=30)

--- Event study ---
EventStudy(n_leads_lags=19, parallel_trends p=0.4382)

 relative_time      coef       se    ci_low  ci_high      p_value
           -12  0.091357 0.647389 -1.177503 1.360216 8.877788e-01
           -11  0.604214 0.588853 -0.549917 1.758345 3.048512e-01
           -10  0.337164 0.525545 -0.692886 1.367214 5.211651e-01
            -9  0.933859 0.565141 -0.173797 2.041515 9.844579e-02
            -8  0.321641 0.473937 -0.607258 1.250540 4.973544e-01
            -7  0.326798 0.547302 -0.745895 1.399491 5.504358e-01
            -6  0.479547 0.520068 -0.539767 1.498862 3.564839e-01
            -5  0.605349 0.511679 -0.397524 1.608222 2.367838e-01
            -4 -0.371209 0.609320 -1.565455 0.823038 5.423804e-01
            -3  0.332929 0.796250 -1.227693 1.893550 6.758589e-01
            -2  0.729011 0.421330 -0.096782 1.554803 8.358396e-02
             0  2.557433 0.501658  1.574200 3.540665 3.433402e-07
             1  1.850618 0.655927  0.565024 3.136212 4.781800e-03
             2  2.749058 0.519796  1.730278 3.767839 1.231688e-07
             3  2.656870 0.645750  1.391224 3.922517 3.881962e-05
             4  2.456896 0.694314  1.096066 3.817727 4.022624e-04
             5  3.002730 0.615348  1.796671 4.208789 1.062316e-06
             6  2.095124 0.592293  0.934250 3.255998 4.042281e-04
             7  2.183609 0.537912  1.129320 3.237898 4.919591e-05

--- Same model, with parallel trends VIOLATED (diverging trends) ---
DiD(ATT=+5.078, SE=0.236, 95% CI [+4.615, +5.541], p=0.0000, n_obs=600, n_units=30)
Parallel-trends F-test p-value: 0.0000
(Lower p-value => leads are jointly nonzero => PT likely violated.)
```

## When DiD helps (and when it doesn't)

| Scenario | DiD works? |
|---|---|
| Single treatment date, multiple treated + control units, parallel pre-trends | ✅ Ideal |
| Many small treatment effects across many time periods | ✅ Event study reveals dynamics |
| Staggered rollout (different units treated at different times) | ⚠️ TWFE biased; use Callaway-Sant'Anna |
| Treatment correlated with pre-trends | ❌ Parallel-trends fails. Consider SC, matching, or controls |
| One treated unit | ❌ Use synthetic control instead |
| Anticipation (units change behavior before treatment) | ⚠️ Bias toward 0 if forward-looking |

## DiD vs Synthetic Control

| | DiD | Synthetic Control |
|---|---|---|
| Treated units | Many | One (or a few) |
| Inference | Cluster-robust SEs / wild bootstrap | Permutation (in-space placebos) |
| Identifying assumption | Parallel trends | Donor pool spans treated unit's pre-trajectory |
| Diagnostic | Lead coefficients ≈ 0 | RMSPE-ratio rank vs placebos |
| When it shines | Many similar units, one event | One distinctive unit, rich pre-period |

I built case study 02 (synthetic control) and this one as deliberate complements.

## Limitations & what I'd do next

1. **Fuller Callaway-Sant'Anna / Sun-Abraham.** The shipped `cs_staggered_att` is the unconditional, never-treated version. Extend it with a not-yet-treated control group, covariate-conditioned (doubly-robust) ATT(g,t), and analytical influence-function standard errors; add Sun-Abraham as an event-study alternative.
2. **Wild cluster bootstrap.** With few treated clusters (< 30), cluster-robust SEs are anti-conservative. Implement Cameron-Gelbach-Miller (2008) wild bootstrap.
3. **Triple-difference (DDD).** When parallel trends are suspect within a single market but might hold across a sub-population (e.g., "young vs old users in treated vs control countries"), DDD differences out the within-market trend.
4. **Real-data replication.** The classic Card-Krueger (1994) New Jersey minimum wage data is a small public CSV that's worth a side notebook.

The event-study plot (coefficients with 95% CIs against relative time, line at the treatment date) already ships as the hero chart; it is built by [`docs/make_hero.py`](docs/make_hero.py).

## References

- Card & Krueger (1994). *Minimum Wages and Employment.* AER.
- Bertrand, Duflo, Mullainathan (2004). *How Much Should We Trust Differences-in-Differences Estimates?* QJE.
- Goodman-Bacon, A. (2021). *Difference-in-Differences with Variation in Treatment Timing.* J Econometrics.
- Callaway, B., & Sant'Anna, P. (2021). *Difference-in-Differences with Multiple Time Periods.* J Econometrics.
- Sun, L., & Abraham, S. (2021). *Estimating Dynamic Treatment Effects in Event Studies.* J Econometrics.
- Roth, J. (2022). *Pretest with Caution.* AER:Insights.
