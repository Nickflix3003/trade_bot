I'll synthesize these findings into a focused engineering brief. This is a synthesis task — the findings are comprehensive and consistent, so I'll resolve the few conflicts, prioritize, and output a concrete spec.

# Trading-Bot Research Lab — Engineering Brief

**Scope:** A paper-only, event-driven Python simulator extended into a research lab: a leak-free OOS evaluation harness, parameter/evolutionary search, and PyTorch **DQN + PPO** agents wrapped as Strategies and run through the *same* engine as rule-based strategies. Daily bars, single-asset → small-portfolio.

**The one non-negotiable design rule:** every strategy — rule-based, evolved, or RL — is a **pure target-weight emitter** that flows through the identical `PaperBroker` (slippage + commission) and risk manager. Fairness is structural, not aspirational. Train and evaluate against the *same* friction model; an agent trained frictionless over-trades and dies.

---

## 1. Priorities (build in this order)

The findings agree overwhelmingly on one thing: **evaluation discipline is higher-leverage than the agents.** A lucky PPO seed and an overfit grid-search winner are the same failure. So:

1. **P0 — OOS harness + honest accounting** (purged/embargoed CV → CPCV, Deflated Sharpe, PBO, trial ledger). Build this *first*; everything else writes into it.
2. **P1 — Engine contract hardening** (anti-lookahead invariant, friction inside training, turbulence gate, baseline suite as real Strategies).
3. **P2 — Search layer** (Optuna study: Random → CMA-ES → NSGA-II; anti-overfit composite fitness).
4. **P3 — DQN baseline** (discrete target-weight buckets), gated on beating buy-and-hold OOS on Deflated Sharpe.
5. **P4 — PPO continuous sizing** + differential-Sharpe/drawdown rewards.
6. **P5 — Ensemble selection** (validation-Sharpe pick per rolling window + turbulence kill-switch).

Rationale: the literature's central finding is that ~90% of "edges" are multiple-testing artifacts. If you build agents before the gate, you will ship a flukes.

---

## 2. The RL Environment: State / Action / Reward

### 2.1 State (observation)

**Feed only stationary, decision-time-available features.** Never raw price or raw MA levels. FinRL's canonical dim is `d = 1 + 2N + K·N` (cash + price&holdings per asset + K indicators per asset); for a single asset with our feature set that's a small vector, stacked over a look-back window.

**Default ~12-feature basis per asset** (drop anything ablation doesn't justify — most technical indicators are collinear: VIF ≫ 5, condition number ~500k, so a small non-redundant basis beats 20 indicators):

| Group | Feature | Notes |
|---|---|---|
| Momentum | returns over {1, 5, 21, 63, 126, 252}d | multi-horizon; use 12-1 skip-month variant on long horizons |
| Oscillator | RSI-14 | already bounded 0–100 |
| Trend | MACD-hist **or** close/SMA-50 ratio | one representative, not both |
| Volatility | 20d realized vol; ATR-14 (% of price) | for sizing/regime, **not** direction |
| Volume | relative volume (vol / rolling-mean vol) | never raw share count |
| Mean-reversion | 20d rolling price z-score | same transform as normalization |
| **Position state** | current weight, unrealized drawdown, bars-in-trade | **mandatory** — makes the MDP Markovian; this is what lets the agent avoid churn |

**Memory:** stack a look-back window of 20–60 daily bars. **No RNN in v1** — only add an LSTM/GRU if you stop stacking the window.

### 2.2 Action (the target-weight ladder)

Climb the ladder; don't start at the top:

- **DQN → discrete target-weight buckets.** v1: `{short −1, flat 0, long +1}`. Then 5 buckets `{0, 0.25, 0.5, 0.75, 1.0}` (long-only) or `{−1…+1}`. The Strategy decodes the argmax action to a target weight.
- **PPO → continuous action `a ∈ [−1,1]`**, tanh-squashed to a target weight (`[−1,1]` long/short or `[0,1]` long-only); portfolio variant uses softmax so weights sum to 1.

**Action-space pitfall:** a long-only/softmax space hides short-side risk and makes the "strategy" mostly market beta. Ensure the agent can choose **flat/cash**, and always benchmark against buy-and-hold.

### 2.3 Reward (the ladder, with cost baked in)

Every reward is **net-of-cost** and includes an explicit **turnover penalty** `cost·|F_t − F_{t-1}|` so the agent internalizes friction. Use a **decomposed, separately-logged reward** so you can audit which term the agent is actually optimizing (catches reward hacking early):

```
r_t = net_log_return − λ_turn·|Δweight| − λ_dd·drawdown_penalty + λ_vol·vol_target_term
```

Reward progression:

1. **Net log-return** `ln(V_t/V_{t-1})` — scale-free, additive. (If using $-PnL instead, scale by ~1e-4 to keep gradients sane.) Start here.
2. **Differential Sharpe Ratio** (Moody & Saffell, NIPS 1998) — online risk-adjusted reward. Maintain EMA moments with `η ≈ 1/lookback`:
   ```
   A_t = A_{t-1} + η·(R_t − A_{t-1});  B_t = B_{t-1} + η·(R_t² − B_{t-1})
   D_t = (B_{t-1}·dA − 0.5·A_{t-1}·dB) / (B_{t-1} − A_{t-1}²)^{3/2}
   ```
   where `dA = R_t − A_{t-1}`, `dB = R_t² − B_{t-1}`. Summing `D_t` approximates the windowed Sharpe.
3. **Drawdown/Sortino-penalized** variant if tail risk is the concern.

**Caveat (conflict resolved):** finance penalties (drawdown, turnover) are **not** potential-based, so they change the optimal policy and can be gamed. Keep them transparent and decomposed; validate the shaped optimum is still the policy you want. **Decouple training reward from evaluation metrics** — train on differential Sharpe, score on the shared metric panel (§6).

---

## 3. Algorithms: DQN + PPO (and why)

Empirical consensus: **no algorithm wins everywhere** — PPO tends to win cumulative return (~62% in one study), A2C/SAC/TD3 often win Sharpe (A2C hit 2.11). So:

- **DQN** = the simple discrete baseline. Fragile on noisy financial rewards (overestimates Q). **Mandatory:** Double-DQN + target net (soft `τ` update) + replay buffer + reward scaling/clipping + ε-greedy. Only ever a baseline.
- **PPO** = the production workhorse. On-policy actor-critic, handles discrete **and** continuous, most stable to tune. Bonus: lowest measured PBO (**8.0%** vs TD3 9.6%, SAC 21.3%) — prefer it when data is limited.

**Use Stable-Baselines3 (or clean PyTorch); do not hand-roll.** Mirror FinRL's env contract for comparability.

### Hyperparameters (literature defaults that work)

**Networks are SMALL** — daily-bar trading needs ~hundreds of params, not deep nets. Two hidden layers of 64 (up to 128) units, **tanh**. Bigger nets memorize the single historical price path.

| | PPO | DQN / SAC / TD3 |
|---|---|---|
| net | [64,64] tanh | [64,64] |
| lr | 3e-4 | 1e-3 |
| batch | 64 | 256 |
| other | n_steps=2048, n_epochs=10, clip=0.2, gae_λ=0.95, vf_coef=0.5 | buffer=1e6, τ=0.005 |
| γ | 0.99 (consider 0.9 for a myopic agent less prone to fitting spurious long trajectories) | 0.99 |
| ent_coef | **0.005–0.01** — financial reward landscapes are flat; entropy keeps exploration alive | — |

Keep training **short** (over-training memorizes the path). Raise `ent_coef` if the policy collapses to a constant action.

---

## 4. Evaluation Protocol (the heart of the lab)

### 4.1 The harness (P0)

Build around an **immutable performance-matrix artifact**: every backtest/RL run writes its **per-period return vector** to a Parquet store keyed by `(market, config_id, seed)`. **Never log only summary Sharpes** — you cannot reconstruct DSR/PBO/effective-N from them.

**Validation stack, in order of rigor:**

1. **Walk-forward** (anchored *and* rolling, IS:OOS ≈ 4:1, ≥8 windows). Require **Walk-Forward Efficiency** (OOS return / IS return) ≥ 0.5 in **both** modes. Invalidate if any single trade/period contributes >50% of net profit.
2. **Purged + Embargoed CV** — purge train samples whose label window overlaps the test fold; embargo ~1–5% of `T` immediately after each fold. **Plain k-fold is invalid** on time series (overlapping labels leak).
3. **CPCV** (the target) — N contiguous groups, k test groups → `C(N,k)` splits, `φ = (k/N)·C(N,k)` distinct OOS **paths**. Report a **distribution** (median + IQR + 5th-percentile path Sharpe), not a point. Measured: CPCV gives lower PBO than walk-forward (17.5%) or k-fold (7.9%).

**Tooling:** use `skfolio.model_selection.CombinatorialPurgedCV` (sklearn-compatible, maintained, has purge+embargo + `cross_val_predict`). `mlfinlab` as reference only. Port the ~30-line CSCV PBO loop and ~20-line DSR/PSR functions from `scipy.stats.norm`.

### 4.2 Multiple-testing correction (the verdict layer)

Search + seed-sweeps **are** multiple testing. Report **never raw Sharpe**.

**Deflated Sharpe Ratio** (require **DSR > 0.95**):
```
DSR = Φ( (SR̂ − SR0)·√(T−1) / √(1 − γ3·SR̂ + ((γ4−1)/4)·SR̂²) )
SR0 = √V[SR_n] · ( (1−γ)·Φ⁻¹[1−1/N] + γ·Φ⁻¹[1−1/(N·e)] )
```
γ = 0.5772 (Euler-Mascheroni), `V[SR_n]` = cross-sectional variance of the N trial Sharpes. **`SR0` grows with N — every extra config raises the bar.** Skew/kurtosis matter: negative skew/fat tails *lower* DSR (correctly).

**Effective N, not literal N:** 150 correlated grid points are not 150 bets. Cluster the trials' **return streams** (ONC / hierarchical clustering) and set N = number of clusters. *But you must actually estimate it* — both over-counting (discard real edges) and under-counting (ship flukes) are fatal. This requires the full per-period return matrix (§4.1).

**Probability of Backtest Overfitting** (require **PBO < 0.10**, the FinRL-Crypto threshold): CSCV with S≥16 submatrices; logit-rank the IS-best config's OOS rank; `PBO = fraction with logit ≤ 0`. A high PBO is a verdict on your **search procedure**, not just the strategy — grabbing the runner-up doesn't fix it.

**Multiple-testing haircut alternative:** for huge M (param + RL sweeps), prefer **Harvey-Liu BHY** (FDR control, accounts for correlation) over Bonferroni (too conservative, rejects everything). The haircut is non-linear — the flat "halve the Sharpe" rule is wrong.

### 4.3 Seeds, paths, and the holdout

- **Seeds are a first-class axis.** RL is unstable across seeds with *identical* hyperparameters ("Deep RL that Matters"). Fix a seed grid (≥10, target ~20 via Colas power analysis), run **all** of them, report **median + IQR — never the best seed, never the top-k average** (that manufactures spurious superiority). Compare agents with **Welch's t-test** (α < 0.05, Bonferroni-corrected across configs compared).
- **Many simulated paths, not the one history.** The market gives one macro path; an agent that wins on it may have memorized it. Add a synthetic/bootstrap evaluation mode (§5).
- **One untouched holdout tail.** Carve off the most recent ~20–30% (and/or unseen markets) before any search. Touched **exactly once**, at the very end. Re-peeking turns it in-sample.
- **Project-lifetime trial ledger** (append-only): the multiple-testing penalty is **cumulative across sessions**. Print cumulative N at the top of every report. Resetting per-search is the #1 self-deception.

**Promotion gate (encode as a pytest test):** `DSR > 0.95` (effective N, honest cumulative count) **AND** `PBO < 0.10` **AND** WFE ≥ 0.5 both modes **AND** positive median CPCV-path Sharpe **AND** beats buy-and-hold + 60/40 + risk-parity on Information Ratio **AND** survives the one-shot holdout. Anything failing stays research-only.

---

## 5. Market Set & Synthetic Data

**Real basket:** liquid ETFs (low survivorship risk) + a few single names + 2–3 major crypto. Note the (small but real) survivorship caveat for the single-name and crypto sleeves; prefer point-in-time universes where feasible. **Cache raw vendor data immutably** (Parquet keyed by `source+symbol+asof`), split *after* caching, keep a manifest of date ranges per split — deterministic, never silently re-download revised history.

**Synthetic stress layer** (controllable + auditable beats a GAN). Layer three generators, each seeded:

1. **Regime-switching Markov chain** for the macro state path (fit a 3–4 state Gaussian HMM via `hmmlearn` on real returns+vol+trend; read off per-state (μ,σ) and transition matrix). Regimes **persist** — diagonal `p_ii ≈ 0.95–0.99` daily (expected duration `1/(1−p_ii)`). Don't let it flip every few bars.
2. **Per-regime GARCH(1,1)/GJR-GARCH** with **Student-t** innovations (`arch` library) for vol clustering, fat tails, leverage effect. α+β ≈ 0.94–0.99; ν ≈ 4–8.
3. **Merton jump-diffusion** (optional Hawkes self-exciting intensity) for crashes — negative `jump_mean`. GBM/plain-GARCH under-represent tails (real daily kurtosis 5–30).

**Block bootstrap** of real returns for low-assumption alternate histories: `arch` **StationaryBootstrap** + `optimal_block_length()` (Politis-White). Resample the **same block indices across all assets** to preserve cross-asset correlation (independent bootstrap destroys it).

**Acceptance test (CI gate):** any synthetic source must pass Cont's stylized facts — `ACF(returns)≈0`, slowly-decaying positive `ACF(|returns|)`, excess kurtosis > 0, negative leverage correlation. Fail the build if a generator regresses.

**Discriminating test suite:** a fixed library of regime blocks — synthetic bull grind, Hawkes-clustered crash, real-2008, real-2020-COVID, real-2022 bear, flat-chop — across multiple markets. Score per-scenario *and* aggregate; surface strategies that only win in one regime. Run 200–1000 Monte Carlo paths per scenario; compare on the **distribution** (5th-percentile P&L, probability of ruin), not one path.

---

## 6. Baselines, Fitness & Metrics

### 6.1 Baselines (all as first-class Strategy objects, same engine, same costs)

`BuyAndHold`, `EqualWeight`, `SixtyForty`, `MACrossover` (SMA-50/200), `RiskParity` (inverse-vol), and — **mandatory** — `RandomActionAgent` (same wrapper as the DRL policies). The random-action agent is the decisive sanity check that the learned policy beats its own action distribution and the env isn't leaking alpha. Running baselines with cheaper cost assumptions rigs the comparison.

### 6.2 Search fitness (anti-overfit composite)

Optimize/select on **OOS** risk-adjusted return, never in-sample net profit:

```
fitness = mean_OOS_Sharpe_across_markets
        − λ1·std_OOS_Sharpe_across_markets    # cross-regime consistency
        − λ2·num_active_params                # complexity / covariance penalty
        − λ3·max_drawdown
```

Prefer a **robust plateau over a sharp peak** — accept a config only if its parameter neighborhood also scores well OOS. Reward consistency across markets/regimes (mean or worst-case).

### 6.3 Search layer (escalate, don't default-high)

One Optuna study, swappable samplers behind the same objective:

- **RandomSampler** — always-on baseline (Bergstra-Bengio: beats grid under low effective dimensionality). **Avoid grid search beyond 2–3 params** (curse of dimensionality).
- **CmaEsSampler** — continuous correlated params; sample-efficient when each eval is a full backtest. `popsize = 4 + ⌊3·ln N⌋`, `sigma0 ≈ ¼` of each (scaled) param range; **normalize params first**.
- **NSGAIISampler** — true multi-objective (return vs drawdown vs turnover) → Pareto front.
- **DEAP `eaMuPlusLambda`** (elitist (μ+λ), never loses the best) as the reference GA: tournsize=3, cxpb≈0.9, mutpb≈0.1–0.2 (`mutPolynomialBounded`), HallOfFame, **constraint-repair decorator** so operators never emit invalid genes (e.g. `low_threshold < high_threshold`, integer lookbacks). Disabling mutation entirely (a common writeup mistake) risks premature convergence — repair, don't delete.

The `objective()` runs a full backtest through the existing engine on the CPCV splitter and returns OOS risk-adjusted return. Wire the **trial count N directly into SR0**.

### 6.4 Metric panel (report per strategy)

Net-of-cost CAGR, annualized vol, **Sharpe**, **Information Ratio vs each benchmark** (`(Rp−Rb)/TrackingError` — "did it add value over an *investable* benchmark", not just vs risk-free), max drawdown, **Calmar** (CAGR/maxDD), **turnover**. Annualize daily ratios by √252. Report RL as a **delta vs the best baseline with a significance test** — no standalone equity curve. RL often buys cumulative return with hidden drawdown/turnover risk, so never headline raw return.

### 6.5 Cost stress

Re-run winners at slippage/commission **1.5× and 3×**, with execution delayed one extra event, and on held-out markets the agent never trained on. A real edge degrades gracefully; an overfit one collapses.

---

## 7. Ensemble & Production Safety

**Headline RL Strategy = FinRL/Yang-2020 ensemble pattern** (the most-cited robust recipe): train DQN + PPO (later A2C/SAC/TD3) on a growing window, retrain quarterly, and each rebalance **deploy whichever agent had the best Sharpe on the most recent validation window**. This converts seed/algorithm instability into a robustness feature and hedges the "no algo wins everywhere" finding.

**Turbulence kill-switch** (rule-based overlay, reuses the risk manager): Mahalanobis-distance turbulence index of current returns vs history; above threshold (~99th pct / FinRL's ~250) the risk manager **clamps the RL target weight toward flat** regardless of policy output. Independent of the learned policy.

---

## 8. Anti-Lookahead Contract (tested invariant)

The event-driven engine is the biggest asset *if* the policy can never peek. Bind it as a tested invariant:

- Decide at time `t` using info through `t` (closed bar); **fill at `t+1` open** (or next event); MTM timestamps strictly separated.
- **Normalization is the silent killer.** Use **causal rolling (preferred, 60–100 bar) or expanding z-score** using only timestamps `< t`. Fit scalers on **train only**, freeze, forward-fill the last observed statistic to valid/test. Full-sample z-score/percentile "normalization" is the classic cheat.
- Add a **unit test asserting the transform at index `t` depends only on rows `< t`**, and a test asserting no test-window sample appears in any training fold (purge/embargo correctness). Leakage bugs are silent and catastrophic.
- Friction inside the **training reward**, not just evaluation. Guard with a test that the training env's cost model equals the PaperBroker's.

---

## 9. Reproducibility

Deterministic seeding across Python/NumPy/PyTorch/env + torch deterministic flags; a resolved-config snapshot stored per run; canonical artifact paths; strict chronological splits. **Pre-register each campaign** (hypothesis, feature set, search space, N cap, gates) before running — operationalizes the anti-p-hacking discipline and makes any claimed edge auditable.

---

## 10. Phase Plan (gates)

| Phase | Build | Gate to proceed |
|---|---|---|
| **P0** | Perf-matrix artifact; DSR/PBO/effective-N functions; CPCV (skfolio); walk-forward (anchored+rolling); trial ledger; promotion-gate pytest | Harness reproduces a known DSR/PBO on a synthetic fixture; leakage tests pass |
| **P1** | Anti-lookahead contract + tests; baseline suite (incl. RandomActionAgent); turbulence gate; friction-in-training test | All baselines run through one engine with identical costs |
| **P2** | Optuna study (Random→CMA-ES→NSGA-II / DEAP); composite fitness; N→SR0 wiring | Search emits per-trial return matrix; reports DSR not raw Sharpe |
| **P3** | DQN: discrete buckets, Double-DQN + target net, [64,64] tanh, net-log-return − turnover reward | **Beats buy-and-hold OOS on Deflated Sharpe** across ≥10 seeds |
| **P4** | PPO: continuous tanh-squashed sizing, differential-Sharpe → drawdown reward, SB3 defaults | Beats random-action + MA-rule across seeds (Welch's t); clears full promotion gate |
| **P5** | Ensemble (validation-Sharpe selection per quarter) + turbulence kill-switch | Ensemble ≥ best single agent on median CPCV-path Calmar/IR |

---

### Conflicts resolved
- **Walk-forward vs CPCV:** not either/or — walk-forward first (cheap, with WFE check), CPCV as the rigorous distribution-producing target. Both required.
- **Best algo:** no winner; **PPO is the default** (return + lowest PBO), DQN the simple baseline, ensemble selection is the real answer.
- **Reward shaping:** risk-adjusted/decomposed rewards are recommended *but* finance penalties aren't policy-invariant — keep them transparent, decouple training reward from eval metrics, audit the shaped optimum.
- **Effective N:** use clustered effective N, not literal config count, *and not* a hand-asserted number — estimate it from logged return streams.
- **Synthetic data:** parametric regime-switching-GARCH+jumps over GANs for a controllable, auditable stress lab.
