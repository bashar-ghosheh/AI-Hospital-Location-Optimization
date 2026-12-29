# AI Hospital Location Optimization

Comparison of **Hill Climbing (HC)** and **Simulated Annealing (SA)** on a facility-location optimization problem implemented in C, paired with a Python analysis and visualization pipeline.

Built by **Amro Qutna** and **Bashar Ghosheh** for Artificial Intelligence (ENCS3340, Dr. Yazan Abu Farha, Birzeit University).

## Problem Formulation

- **100 population points** placed on a `100 × 100` grid, each with a random population weight (`1–10`).
- **100 candidate hospital sites** on the same grid.
- **State encoding:** binary vector of length 100 (`state[j] = 1` opens a hospital at candidate `j`).
- **Objective function to minimize:**

  ```text
  cost(state) = sum(weight_i * distance_to_nearest_open_hospital) + lambda * (number of open hospitals)
  ```

  States with zero open hospitals receive a large infeasibility penalty. Sweeping `lambda` over `{1, 10, 50, 100}` evaluates the tradeoff between travel distance and hospital construction cost.

## Algorithms and Tech Stack

- **C (`main.c`, standard library only):**
  - Reproducible synthetic grid generation (`srand(368)`).
  - **Hill Climbing:** random initial state (15% open probability), single-bit-flip neighbors, 500 iterations, accepts strictly improving moves.
  - **Simulated Annealing:** same neighbor operator, initial temperature `T = 1000.0`, geometric cooling `alpha = 0.95`, accepts worse moves with probability `exp(-delta / T)`.
  - Runs 10 independent trials per `lambda` for both algorithms and exports `metrics.csv`, `population.csv`, and `candidates.csv` (snapshot captured at `lambda = 50`).
- **Python (`main.py` — pandas, numpy, matplotlib, seaborn):**
  - Reads the exported CSVs and generates 7 analysis figures (`1_lambda_vs_hospitals.png` through `7_sa_alpha_tuning.png`), including a separate cooling-rate study (`alpha` in `{0.99, 0.999, 0.9999}`).

## Benchmark Results (from `metrics.csv`, 10 Runs per `lambda`)

| `lambda` | HC Avg Hospitals | SA Avg Hospitals | HC Avg Cost (± SD) | SA Avg Cost (± SD) | SA Cost Change vs HC | HC Avg Time (s) | SA Avg Time (s) | Head-to-Head Wins (SA / HC) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 57.5 | 57.3 | 2836.73 (± 7.47) | 2833.29 (± 1.12) | -0.12% | 0.127 | 0.154 | 9 / 1 |
| 10 | 46.2 | 45.7 | 3313.57 (± 19.51) | 3302.83 (± 6.40) | -0.32% | 0.094 | 0.127 | 7 / 3 |
| 50 | 26.7 | 27.0 | 4758.04 (± 45.48) | 4758.07 (± 59.23) | +0.00% | 0.060 | 0.076 | 5 / 5 |
| 100 | 22.0 | 21.7 | 6096.24 (± 50.10) | 6057.51 (± 83.61) | -0.64% | 0.049 | 0.070 | 7 / 3 |

- Simulated Annealing lowered mean objective cost by **0.12%**, **0.32%**, and **0.64%** at `lambda = 1, 10, 100` respectively, while tying Hill Climbing on average at `lambda = 50` (4758.07 vs 4758.04, 5 wins each).
- SA consistently took ~21%–43% longer per run because evaluating and accepting uphill moves keeps exploration active across cooling steps.

### Key Plots

![Objective Cost vs Lambda](plots/3_lambda_vs_cost.png)

![Geographic Map of Selected Hospitals at Lambda 50](plots/6_map_visualization.png)

![Simulated Annealing Cooling Rate Tuning](plots/7_sa_alpha_tuning.png)

All 7 pre-generated figures are in [`plots/`](plots/), and the full write-up is in [`Report AI Project.pdf`](Report%20AI%20Project.pdf).

## Build and Run

```bash
# 1. Compile and run the C benchmark (generates metrics.csv, population.csv, candidates.csv)
gcc -O2 -Wall -Wextra main.c -o hospital_sim -lm
./hospital_sim

# 2. Regenerate all 7 plots in the current directory
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install pandas numpy matplotlib seaborn
python main.py
```

## Project Structure

- `main.c` — C implementation of problem generator, Hill Climbing, Simulated Annealing, and CSV export
- `main.py` — Python visualization script and SA `alpha` cooling-schedule experiment
- `metrics.csv`, `population.csv`, `candidates.csv` — benchmark outputs from the reference run
- `plots/` — 7 generated PNG analysis plots
- [`Report AI Project.pdf`](Report%20AI%20Project.pdf) — full project report

## What We Learned

- On moderate-size facility-location instances (`N=100, M=100`), stochastic local search (HC) already lands close to SA's objective values, so SA's advantage shows up mostly in tighter variance at low `lambda` and modest cost reductions at higher penalty weights, at a measurable runtime cost.
- Tuning SA's cooling rate `alpha` directly controls whether the search escapes local optima before freezing; rapid cooling converges almost like greedy hill climbing.

## License

[MIT](LICENSE)
