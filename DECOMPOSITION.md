# DECOMPOSITION — the task in named parts, before any code
## 1. The subproblems

1. **Shop Environment & Exact Evaluator (`ShopParams` and scoring harness):** Models the synthetic retail shop dynamics—inventory transitions (stock levels 0 to 10), stochastic daily demand, unit margins, optional fixed delivery fee K, and valid capacity-bounded orders (s + a <= 10)—while also providing exact policy evaluation over an endless horizon (gamma = 0.95).
2. **Model-Free Heuristic Search (`Order-up-to Sweep`):** Searches over candidate threshold policies ("if stock < S, order up to S" for S in 0..10) using simulated shop episodes and random seeds, without inspecting internal transition probabilities.
3. **Exact Model-Based Planning (`Value Iteration`):** Computes the globally optimal ordering policy directly from the known transition probability table P[a, s, s'] and reward table R[s, a] via Bellman optimality backups until convergence.
4. **Model-Free Reinforcement Learning (`Q-Learning`):** Learns action values Q(s, a) purely from sequential daily shop experience (s, a, r, s') using epsilon-greedy exploration and incremental temporal-difference updates, without access to P or R.
5. **Controlled Experiment & Sensitivity Benchmark (`Comparison Harness`):** Executes all three routes under identical evaluation rules, discount factor (gamma = 0.95), and random seeds (0..9) across three regimes: baseline (K = 0), fixed delivery fee (K > 0), and equal day budgets, exporting all measurements to `results.json`.

These five subproblems are mutually exclusive and collectively exhaustive: environment physics, the three distinct algorithmic routes, and the experimental comparison each live in their own boundary with zero duplicated logic. Combining the three solvers into one block was avoided because they rely on fundamentally different information sources (model tables vs. simulator episodes vs. online transitions).

## 2. Inputs, outputs and data flow

| Subproblem | Inputs | Outputs |
| :--- | :--- | :--- |
| **1. Shop Environment** | `ShopParams` (capacity `10`, price `500`, unit cost `300`, `order_fixed_cost` K >= 0, `gamma = 0.95`), policy matrix `pi` (`float[11, 11]`) | `p_next` (`float[11, 11, 11]`), `reward` (`float[11, 11]`), `mask` (`bool[11, 11]`), daily step tuples `(s, a, r, s')`, exact policy score (`float`, in tenge) |
| **2. Order-up-to Sweep** | Simulator access, candidate target levels `0..10`, `episodes` (`int`), `seed` (`int`) | Best threshold policy (`float[11, 11]`), `env_steps` (`int`), exact `score` (`float`) |
| **3. Value Iteration** | `p_next` (`float[11, 11, 11]`), `reward` (`float[11, 11]`), `mask` (`bool[11, 11]`), `gamma` (`float`) | Optimal value vector `v` (`float[11]`), optimal `q` (`float[11, 11]`), optimal policy (`float[11, 11]`), `backups` (`int`), exact `score` (`float`) |
| **4. Q-Learning** | Daily transitions `(s, a, r, s')`, `mask` (`bool[11, 11]`), `steps` budget (`int`), `alpha` (`float`), `epsilon` (`float`), `gamma` (`float`), `seed` (`int`) | Learned `q` (`float[11, 11]`), greedy policy (`float[11, 11]`), `env_steps` (`int`), exact `score` (`float`) |
| **5. Comparison Harness** | Policies from Routes 2–4, `SEEDS = tuple(range(10))`, fee K, `BUDGETS` (`tuple[int, ...]`) | Regret comparison tables, seed variance statistics (`mean`, `sd`, `min`, `max`), `results.json` |

**Data flow sequence:**
1. **Environment -> Solvers:** `ShopParams` initializes the shop. Value Iteration receives the full `(p_next, reward, mask)` tensors; Order-up-to Sweep and Q-Learning receive only interactive daily transitions `(s, a, r, s')` and `mask` controlled by `SEEDS`.
2. **Solvers -> Exact Evaluator:** Each route outputs a policy matrix of shape `(11, 11)` and passes it back to `score_policy(shop, policy, gamma)` to obtain an exact noise-free score in tenge.
3. **Evaluator -> Comparison Harness & `results.json`:** Value Iteration's score establishes the exact optimum; regret (`optimum - route_score`) is computed for every seed and budget regime and saved to `results.json`.

**Handling invalid inputs or failure modes:**
- **Invalid actions (s + a > 10):** Masked out via `mask[s]` (`False` entries); Value Iteration ignores unmasked actions, `epsilon_greedy` samples strictly from `np.flatnonzero(mask[state])`, and `q_update` maximizes only over `mask[next_state]`.
- **Non-convergence / budget exhaustion:** Value Iteration stops safely at a maximum iteration cap if delta does not fall below tolerance; Q-learning handles 100-day calendar resets as truncation (retaining bootstrap value `gamma * max Q(s', a')`) rather than terminal zero-value states.

## 3. Constraints, assumptions and the reason for the split

- **Constraints:**
  - All routes must be scored under the exact same objective (`score_policy` at start stock `5`, endless horizon, `gamma = 0.95`) and evaluated across the exact same `10` seeds (`0..9`).
  - Only CPU and NumPy are permitted (no external RL libraries, GPUs, or APIs).
  - `DECOMPOSITION.md` must be committed to the fork before modifying or committing the notebook.
- **Assumptions:**
  - Stationary, known discrete demand distribution (11 states, 11 actions) with zero delivery lead time and no shelf spoilage.
  - Calendar resets every `100` days during Q-learning experience collection represent episode truncation rather than business closure (future value beyond day 100 is non-zero).
  - Every state-action pair is visited sufficiently often under `epsilon = 0.2` and decaying step size `alpha / (1 + n / 50)` for Q-learning to approach near-optimal values at large budgets.
- **Rejected alternative split:**
  - *Alternative considered:* Splitting the pipeline by **experimental condition** (Subproblem A: Zero-fee shop solver; Subproblem B: Fixed-fee shop solver; Subproblem C: Fixed-day budget solver), where each condition bundles its own planning and learning loops.
  - *Why rejected:* This duplicates the core Bellman backup and Q-learning update logic across three separate modules, risking inconsistent bug fixes and violating separation of concerns. Isolating the environment and algorithms from the experiment harness guarantees that the exact same tested functions are benchmarked across all conditions.
- **Most critical assumption if violated:**
  - Assuming **exact knowledge of the transition matrix P** for Value Iteration. If real-world demand probabilities are misestimated from sparse sales history or shift non-stationarily over time, Value Iteration's "exact" optimum can become suboptimal compared to online adaptive methods like Q-learning.
