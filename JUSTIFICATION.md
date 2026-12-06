# JUSTIFICATION — which route, and why

## 1. Recommendation and target manager

I recommend **Value Iteration** for a shop manager who has reliable historical sales data to estimate daily demand probabilities, and the **Order-up-to Sweep** for a manager running a new shop without a demand model who only has a small observation budget (around 1,000 to 2,200 days). **Q-learning** is only recommended when the transition dynamics are unknown and the manager can afford at least 3,000+ simulated or operational days to overcome exploration costs.

- **Data-equipped manager (known demand model):** Choose **Value Iteration**. On the baseline shop (fee K = 0), it reaches the exact optimum of **8,460.2 tenge** with **0.0 regret**, **0 environment days**, and **0.0 standard deviation** across seeds in just **25,476 backups** (0.02 seconds). Even when a delivery fee of **K = 200 tenge** is introduced, it finds the exact optimum of **6,065.5 tenge** in **24,882 backups** with zero experience days.
- **New-shop manager with a tight observation budget (no demand model, <= 2,200 days):** Choose the **Order-up-to Sweep**. At K = 200 tenge, when both model-free methods are restricted to a 1,000-day budget (where the sweep uses its minimum 2 episodes = 2,200 days), the sweep achieves a mean regret of **1,004.2 tenge** (max **1,192.5 tenge**), beating Q-learning's mean regret of **1,327.5 tenge** (max **1,770.9 tenge**).
- **Model-free manager with larger day budgets (>= 3,000 days):** Choose **Q-learning**. At K = 200 tenge, Q-learning's mean regret drops to **392.3 tenge** at 3,000 days, **210.4 tenge** at 10,000 days, **59.5 tenge** at 30,000 days, and **57.1 tenge** at 100,000 days—outperforming the sweep's asymptotic regret plateau of **983.3 tenge** across every budget from 3,000 to 100,000 days.

## 2. Grounding in computational principles

1. **Exact Full-Width Dynamic Programming vs. Sampled TD Updates:**
   Value Iteration applies the Bellman optimality backup simultaneously across all 11 states and 11 actions using exact transition probabilities P[a, s, s']. Because the state-action space is small and gamma = 0.95 guarantees a contraction mapping, full-width sweeps converge to the exact fixed point in 386 sweeps (25,476 backups at K = 0). By contrast, Q-learning updates only one visited (s, a) pair per day from noisy single-day demand realizations using a decaying step size `alpha / (1 + n / 50)`, requiring tens of thousands of transitions to average out demand variance.
2. **Why Delivery Fee K = 200 Breaks Order-up-to Policies:**
   I selected **K = 200 tenge** in Part 4b because 200 tenge equals the gross profit margin of selling a single item (price 500 minus unit cost 300). In Part 4a, at K = 0, ordering small top-ups daily has no penalty, so `order up to 4` matches Value Iteration (`8,460.2 tenge`, regret `0.0`). As K increases (50, 100, 200, 300, 400), the order-up-to regret escalates sharply (`54.3`, `352.1`, `983.3`, `1,896.2`, `2,864.5` tenge). At K = 200, ordering 1 unit yields zero net margin after paying delivery. Value Iteration discovers a two-threshold `(s, S)` band policy (`order up to 6 when stock <= 2`), waiting until stock is low before placing a large bulk order to amortize the 200-tenge fee. Because an order-up-to rule only has one parameter S (it orders whenever stock < S), it cannot hold off ordering at stock 3 or 4, forcing frequent small deliveries and locking in a structural regret of **983.3 tenge**.
3. **Exploration Cost and Seed Variance:**
   Q-learning uses epsilon-greedy exploration (epsilon = 0.2), meaning 20% of days it takes random actions—triggering unnecessary 200-tenge delivery fees or stockouts. Even after 100,000 days at K = 200, Q-learning retains a mean regret of **57.1 tenge** and a seed-to-seed standard deviation of **45.1 tenge** (scores ranging from **5,900.9** to **6,056.7 tenge**), whereas Value Iteration is deterministic (`sd = 0.0`).

## 3. Conditions that would reverse the choice

1. **Multi-Product State Explosion (Curse of Dimensionality):**
   If the shop tracks 10 correlated products instead of 1, the state space grows from 11 to 11^10 (over 25 billion states). Storing P[a, s, s'] and running full Bellman backups in Value Iteration becomes impossible in memory and compute, reversing the choice in favor of function-approximation RL or parameterized `(s, S)` heuristics.
2. **Non-Stationary Demand (Concept Drift):**
   Value Iteration relies on a fixed transition table P. If customer demand shifts due to seasonality or competitors, a precomputed Value Iteration policy becomes outdated, whereas an online Q-learning agent (with a non-decaying step size alpha) continuously adapts directly from daily sales.
3. **Access to a Fast Simulator Without Analytical Equations:**
   If the manager does not know P analytically (due to complex backorder rules or random supplier lead times) but has a fast computer simulator, running Q-learning for 30,000 to 100,000 simulated days achieves a mean regret of **57.1 to 59.5 tenge** without needing any human feature engineering of `(s, S)` rules.

## 4. Limits of this comparison

- **No Model Estimation Error:** Value Iteration was given the exact ground-truth matrices P and R. In practice, P must be estimated from finite historical sales; estimation noise in rare high-demand days could degrade Value Iteration's real-world score below the theoretical optimum reported here.
- **Simplified Retail Physics:** The synthetic shop assumes instant delivery (zero lead time), no product expiration/spoilage, fixed retail prices, and deterministic delivery fees.
- **Untuned Q-Learning Schedule:** Q-learning was evaluated under a single fixed schedule (`epsilon = 0.2`, `alpha = 0.5`, `half_life = 50`). Annealing epsilon toward zero over time would eliminate late-stage exploration regret and reduce seed variance below `45.1 tenge`.

## 5. AI-use declaration

- **Tools used:** Gemini AI assistant.
- **How it was used:** Used only to assist with completing the missing implementation cells in the notebook (`bellman_backup`, `epsilon_greedy`, and `q_update`) and verifying NumPy syntax. All analysis, experimental interpretations, and written conclusions in `DECOMPOSITION.md` and `JUSTIFICATION.md` were written independently by me based on the outputs produced by my own notebook runs.
- **Verification:** All code was executed top-to-bottom in Google Colab, verified against the provided unit tests (`check_bellman_backup` and `check_q_learning`), and every numerical figure in this report was taken directly from the notebook outputs and `results.json`.
