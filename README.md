# Contextual Multi-Armed Bandits for Online Search Ranking

[![Python 3.10+](https://shields.io)](https://python.org)
[![NumPy](https://shields.io)](https://numpy.org)
[![Tests](https://shields.io)](#5-repository-structure--quickstart)

An end-to-end research and engineering framework for **online search result re-ordering under partial bandit click feedback**, paired with **unbiased counterfactual off-policy evaluation (OPE)**.

Built from scratch in NumPy/SciPy without heavy RL abstractions to expose the exact linear algebra, posterior sampling, and importance-weighting mechanics behind modern search and recommendation ranking systems.

---

## 1. Problem Formulation

In two-stage information retrieval (e.g., BM25 / Bi-Encoder retrieval followed by neural reranking), static rankers suffer from two structural bottlenecks:
1. **Cold-Start Exploration:** Newly indexed documents lack historical click-through signals and remain buried beneath stale incumbents.
2. **Partial Bandit Feedback:** At round t, the system observes a query \(q_t\) and K candidate documents \(\{d_{t,1}, \dots, d_{t,K}\}\) represented by joint feature vectors \(x_{t,a} \in \mathbb{R}^d\). Only the displayed document \(a_t\) yields a binary click reward \(r_t \in \{0, 1\}\); counterfactual rewards for unshown candidates remain unobserved.

The objective is to minimize cumulative regret over horizon T:

\[\text{Regret}(T) = \sum_{t=1}^{T} \left( \max_{a \in [K]} \mathbb{E}[r_{t,a} \mid x_{t,a}] - \mathbb{E}[r_{t,a_t} \mid x_{t,a_t}] \right)\]

---

## 2. Implemented Algorithms

### A. LinUCB with \(\mathcal{O}(d^2)\) Sherman–Morrison Updates (`DisjointLinUCB` & `SharedLinUCB`)
Assuming linear expected payoffs \(\mathbb{E}[r_{t,a} \mid x_{t,a}] = x_{t,a}^\top \theta^*\), ridge regression estimates \(\hat{\theta}_t = A_t^{-1} b_t\) where \(A_t = \lambda I_d + \sum_{\tau < t} x_{\tau, a_\tau} x_{\tau, a_\tau}^\top\).

At each step, documents are scored via Upper Confidence Bound (UCB) exploration:

\[a_t = \arg\max_{a \in [K]} \left( x_{t,a}^\top \hat{\theta}_t + \alpha \sqrt{x_{t,a}^\top A_t^{-1} x_{t,a}} \right)\]

Rather than inverting \(A_t \in \mathbb{R}^{d \times d}\) in \(\mathcal{O}(d^3)\) per round, we maintain \(A_t^{-1}\) directly and apply the **Sherman–Morrison rank-1 inverse update** in **\(\mathcal{O}(d^2)\)**:

\[A_{t+1}^{-1} = \left(A_t + x_t x_t^\top\right)^{-1} = A_t^{-1} - \frac{A_t^{-1} x_t x_t^\top A_t^{-1}}{1 + x_t^\top A_t^{-1} x_t}\]

* **`SharedLinUCB` (Pooled):** Shares parameters across all query–document pairs, enabling zero-shot generalization to unseen cold-start documents.
* **`DisjointLinUCB`:** Maintains per-arm covariance matrices \((A_{t,a}^{-1}, b_{t,a})\) to capture position-specific bias.

### B. Bayesian Thompson Sampling (`BayesianLinearThompsonSampling` & `BetaBernoulliThompsonSampling`)
* **Contextual Linear TS:** Models weight uncertainty via a Gaussian conjugate posterior \(\theta \mid \mathcal{H}_t \sim \mathcal{N}(\hat{\theta}_t, v^2 A_t^{-1})\). At each round, a parameter hypothesis \(\tilde{\theta}_t\) is sampled via Cholesky decomposition (\(L L^\top = v^2 A_t^{-1}\)) and evaluated greedily: \(a_t = \arg\max_a x_{t,a}^\top \tilde{\theta}_t\).
* **Context-Free Beta–Bernoulli TS:** Conjugate \(\text{Beta}(\alpha_a, \beta_a)\) baseline serving as an ablation to quantify the gain from contextual query–document features.

---

## 3. Counterfactual Off-Policy Evaluation (`src/ope.py`)

Before deploying a learned ranking policy π to live search traffic, we evaluate its expected reward strictly from historical logs \(\mathcal{D} = \{(x_t, a_t, r_t, p_t)\}_{t=1}^N\) collected under a stochastic logging policy π₀, where \(p_t = \pi_0(a_t \mid x_t)\) is the logged propensity score:

| Estimator | Formulation | Key Statistical Property |
| :--- | :--- | :--- |
| **IPS** | \(\hat{V}_{\text{IPS}}(\pi) = \frac{1}{N} \sum_{t=1}^{N} \frac{\pi(a_t \mid x_t)}{p_t} r_t\) | Unbiased under positivity (π₀ > 0); high variance (or clipping bias) when \(p_t\) is small. |
| **SNIPS** | \(\hat{V}_{\text{SNIPS}}(\pi) = \frac{\sum_{t=1}^{N} w_t r_t}{\sum_{t=1}^{N} w_t}, \quad w_t = \frac{\pi(a_t \mid x_t)}{p_t}\) | Self-normalized; trades \(\mathcal{O}(1/N)\) bias for substantially lower variance. |
| **Doubly Robust (DR)** | \(\hat{V}_{\text{DR}}(\pi) = \frac{1}{N} \sum_{t=1}^{N} \left[ \sum_{a} \pi(a \mid x_t)\hat{r}(x_t, a) + w_t\big(r_t - \hat{r}(x_t, a_t)\big) \right]\) | Unbiased if **either** π₀ or the cross-fitted reward model r̂(x,a) is accurate; lowest variance. |

---

## 4. Benchmark Results

### Online Learning & Cold-Start Exploration (T = 8,000 rounds, K = 10 candidates, d = 16 features)

| Policy | Cumulative Regret \(\downarrow\) | Regret Reduction vs. Random | Average CTR \(\uparrow\) | Latency (ms / step) |
| :--- | :---: | :---: | :---: | :---: |
| Random Baseline | 3210.70 | — | 0.5310 | 0.0088 |
| Beta–Bernoulli TS (Context-Free) | 3305.50 | -2.95% | 0.5220 | 0.0236 |
| Disjoint LinUCB | 406.37 | -87.34% | 0.8808 | 0.0373 |
| **Shared LinUCB (\(\mathcal{O}(d^2)\) Sherman–Morrison)** | **295.54** | **-90.80%** | **0.8934** | **0.0301** |
| **Linear Thompson Sampling (Gaussian)** | **215.92** | **-93.27%** | **0.9035** | **0.0476** |

**Key Takeaways:**
* Context-free `Beta–Bernoulli TS` fails to outperform random selection because candidate documents change dynamically across queries.
* `Shared LinUCB` outperforms `Disjoint LinUCB` (**295.54** vs. **406.37** regret) by pooling feature weights across query–document pairs, enabling immediate zero-shot discovery of cold-start documents at **0.0301 ms/step**.
* `Linear Thompson Sampling` achieves the lowest cumulative regret (**215.92**, a **93.3% reduction** over the baseline) and **0.9035** average CTR.

### Counterfactual Off-Policy Evaluation (N = 15,000 Logged Sessions, ε = 0.25 Logging Policy)

| Evaluation Method | Estimated Policy Value | Standard Error (SE) | Abs. Error vs. Ground Truth |
| :--- | :---: | :---: | :---: |
| Logging Policy (π₀) Empirical CTR | 0.5521 | — | — |
| **On-Policy Ground Truth (π)** | **0.8898** | — | **0.0000** |
| Inverse Propensity Scoring (IPS, clipped M=20) | 0.5960 | ± 0.0245 | 0.2938 |
| Self-Normalized IPS (SNIPS) | 0.9019 | — | 0.0121 |
| **Doubly Robust (DR, Cross-Fitted Ridge)** | **0.8889** | **± 0.0076** | **0.0009** |

**Key Takeaways:**
* Under small logging propensities (\(p_t = 0.025\)), weight clipping introduces downward bias in standard `IPS` (**0.5960** vs. **0.8898**), whereas `SNIPS` recovers **0.9019**.
* **Doubly Robust (DR)** combines cross-fitted Ridge reward predictions with importance-weighted residuals to estimate the target policy value within **0.1% of ground truth** (**0.8889** vs. **0.8898**) while reducing standard error by **3.2×** compared to IPS (**0.0076** vs. **0.0245**).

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
