# Contextual Multi-Armed Bandits for Online Search Ranking

[![Python 3.10+](https://shields.io)](https://python.org)
[![NumPy](https://shields.io)](https://numpy.org)
[![Tests](https://shields.io)](#5-repository-structure--quickstart)

An end-to-end research and engineering framework for **online search result re-ordering under partial bandit click feedback**, paired with **unbiased counterfactual off-policy evaluation (OPE)**.

Built from scratch in NumPy/SciPy without heavy RL abstractions to expose the exact linear algebra, posterior sampling, and importance-weighting mechanics behind modern search and recommendation ranking systems.

---

## 1. Problem Formulation

In two-stage information retrieval (BM25 / Bi-Encoder retrieval followed by neural reranking), static rankers suffer from two structural bottlenecks:
1. **Cold-Start Exploration:** Newly indexed documents lack historical click-through signals and remain buried beneath stale incumbents.
2. **Partial Bandit Feedback:** At round `t`, the system observes a query `q_t` and `K` candidate documents represented by joint feature vectors `x_{t,a} ∈ R^d`. Only the displayed document `a_t` yields a binary click reward `r_t ∈ {0, 1}`; rewards for unshown candidates remain unobserved.

The objective is to minimize cumulative regret over horizon `T`:

```text
Regret(T) = sum_{t=1..T} [ max_{a in [K]} E[r_{t,a} | x_{t,a}] - E[r_{t,a_t} | x_{t,a_t}] ]
```

---

## 2. Implemented Algorithms

### A. LinUCB with O(d²) Sherman–Morrison Updates (`SharedLinUCB` & `DisjointLinUCB`)
Assuming linear expected payoffs `E[r | x] = x^T θ*`, ridge regression estimates `θ_hat = A⁻¹ b` where `A = λI + sum(x x^T)`. Documents are scored via Upper Confidence Bound (UCB):

```text
score(a) = x_{t,a}^T θ_hat + α * sqrt( x_{t,a}^T A⁻¹ x_{t,a} )
```

Instead of inverting `A ∈ R^{d×d}` in **O(d³)** per round, we maintain `A⁻¹` directly and apply the **Sherman–Morrison rank-1 update** in **O(d²)**:

```text
u = A⁻¹ x
A_new⁻¹ = A⁻¹ - (u u^T) / (1 + x^T u)
```

* **`SharedLinUCB` (Pooled):** Shares weights across all query–document pairs, enabling zero-shot generalization to unseen cold-start documents.
* **`DisjointLinUCB`:** Maintains per-arm covariance matrices `(A_a⁻¹, b_a)` to capture position-specific bias.

### B. Bayesian Thompson Sampling (`BayesianLinearThompsonSampling` & `BetaBernoulliThompsonSampling`)
* **Contextual Linear TS:** Models parameter uncertainty via a Gaussian conjugate posterior `θ ~ N(θ_hat, v² A⁻¹)`. At each step, a weight vector `θ_sample` is drawn via Cholesky decomposition (`L L^T = v² A⁻¹`) and evaluated greedily: `argmax_a (x_{t,a}^T θ_sample)`.
* **Context-Free Beta–Bernoulli TS:** Conjugate `Beta(α_a, β_a)` baseline serving as an ablation to quantify the gain from contextual query–document features.

---

## 3. Counterfactual Off-Policy Evaluation (`src/ope.py`)

Before deploying a learned ranking policy `π` to live search traffic, we evaluate its expected reward strictly from historical logs `D = {(x_t, a_t, r_t, p_t)}` collected under a stochastic logging policy `π_0`, where `p_t = π_0(a_t | x_t)` is the logged propensity score (`w_t = π(a_t | x_t) / p_t`):

| Estimator | Formula | Key Statistical Property |
| :--- | :--- | :--- |
| **IPS** | `(1/N) * sum( w_t * r_t )` | Unbiased under positivity (`π_0 > 0`); high variance (or clipping bias) when `p_t` is small. |
| **SNIPS** | `sum( w_t * r_t ) / sum( w_t )` | Self-normalized; trades `O(1/N)` bias for substantially lower variance. |
| **Doubly Robust (DR)** | `(1/N) * sum( sum_a π(a|x_t) r_hat(x_t, a) + w_t * (r_t - r_hat(x_t, a_t)) )` | Unbiased if **either** `π_0` or the cross-fitted reward model `r_hat` is accurate; lowest variance. |

---

## 4. Benchmark Results

### Online Learning & Cold-Start Exploration (`T = 8,000` rounds, `K = 10` candidates, `d = 16` features)

| Policy | Cumulative Regret | Regret vs. Random | Average CTR | Latency (ms / step) |
| :--- | :---: | :---: | :---: | :---: |
| Random Baseline | 3210.70 | — | 0.5310 | 0.0088 |
| Beta–Bernoulli TS (Context-Free) | 3305.50 | -2.95% | 0.5220 | 0.0236 |
| Disjoint LinUCB | 406.37 | -87.34% | 0.8808 | 0.0373 |
| **Shared LinUCB (O(d²) Sherman–Morrison)** | **295.54** | **-90.80%** | **0.8934** | **0.0301** |
| **Linear Thompson Sampling (Gaussian)** | **215.92** | **-93.27%** | **0.9035** | **0.0476** |

**Key Takeaways:**
* Context-free `Beta–Bernoulli TS` fails to outperform random selection because candidate documents change dynamically across queries.
* `Shared LinUCB` outperforms `Disjoint LinUCB` (**295.54** vs. **406.37** regret) by pooling feature weights across query–document pairs, enabling immediate zero-shot discovery of cold-start documents at **0.0301 ms/step**.
* `Linear Thompson Sampling` achieves the lowest cumulative regret (**215.92**, a **93.3% reduction** over the baseline) and **0.9035** average CTR.

### Counterfactual Off-Policy Evaluation (`N = 15,000` Logged Sessions, `ε = 0.25` Logging Policy)

| Evaluation Method | Estimated Policy Value | Standard Error (SE) | Abs. Error vs. Ground Truth |
| :--- | :---: | :---: | :---: |
| Logging Policy (`π_0`) Empirical CTR | 0.5521 | — | — |
| **On-Policy Ground Truth (`π`)** | **0.8898** | — | **0.0000** |
| Inverse Propensity Scoring (IPS, clipped M=20) | 0.5960 | ± 0.0245 | 0.2938 |
| Self-Normalized IPS (SNIPS) | 0.9019 | — | 0.0121 |
| **Doubly Robust (DR, Cross-Fitted Ridge)** | **0.8889** | **± 0.0076** | **0.0009** |

**Key Takeaways:**
* Under small logging propensities (`p_t = 0.025`), weight clipping introduces downward bias in standard `IPS` (**0.5960** vs. **0.8898**), whereas `SNIPS` recovers **0.9019**.
* **Doubly Robust (DR)** combines cross-fitted Ridge reward predictions with importance-weighted residuals to estimate the target policy value within **0.1% of ground truth** (**0.8889** vs. **0.8898**) while reducing standard error by **3.2x** compared to IPS (**0.0076** vs. **0.0245**).

---

## 5. Repository Structure & Quickstart

```text
contextual-bandits-ranking/
├── src/
│   ├── __init__.py
│   ├── environment.py     # Search ranking simulator with cold-start & propensity logging
│   ├── bandits.py         # Disjoint/Shared LinUCB, Linear TS, Beta-Bernoulli TS
│   └── ope.py             # IPS, SNIPS, Cross-Fitted Ridge, Doubly Robust estimators
├── scripts/
│   └── run_benchmark.py   # Online regret simulation + counterfactual OPE benchmark
├── tests/
│   └── test_math.py       # Unit tests for Sherman-Morrison accuracy & OPE unbiasedness
└── requirements.txt
```

### Run Tests & Benchmark

```bash
pip install -r requirements.txt

# Verify Sherman-Morrison numerical accuracy and IPS/DR unbiasedness
python -m pytest -v

# Run full online ranking & off-policy evaluation benchmark
python -m scripts.run_benchmark
```

---

## References
* Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW.
* Agrawal, S., & Goyal, N. (2013). *Thompson Sampling for Contextual Bandits with Linear Payoffs*. ICML.
* Dudík, M., Langford, J., & Li, L. (2011). *Doubly Robust Policy Evaluation and Learning*. ICML.

