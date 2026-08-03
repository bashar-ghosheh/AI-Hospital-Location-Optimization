# AI Hospital Location Optimization

A comparison of **Hill Climbing (HC)** and **Simulated Annealing (SA)** for solving a facility-location problem: deciding which candidate sites, out of a set of possible locations, should have a hospital built on them so that patient travel distance and construction cost are jointly minimized.

Built for the AI course project (Dr. Yazzan Abu Farha) by Amro Qutna and Bashar Ghosheh.

## Problem formulation

- **100 population points**, each with coordinates on a 100×100 grid and a random weight (1–10) representing how many people live there.
- **100 candidate hospital sites**, also randomly placed on the same grid.
- A **binary state vector** of length 100 encodes the solution: `state[j] = 1` means a hospital is built at candidate site `j`.
- **Objective function** to minimize:

  ```
  cost(state) = Σ (weight_i × distance to nearest open hospital) + λ × (number of open hospitals)
  ```

  The first term is the total weighted travel distance patients must cover. The second term penalizes building more hospitals, with `λ` controlling the tradeoff between accessibility and construction cost. If no hospital is open, the state is infeasible and receives a large penalty cost.

The experiment sweeps over four values of `λ` (1, 10, 50, 100) to see how the penalty weight shifts the optimal number and placement of hospitals.

## Algorithms

**Hill Climbing**
- Starts from a random state (each site independently has a 15% chance of being open).
- At each iteration, flips one random bit (opens/closes one hospital) and keeps the change only if it strictly lowers the cost.
- Runs for a fixed number of iterations (500) and returns the best state seen.

**Simulated Annealing**
- Same random start and single-bit-flip neighbor generation.
- Always accepts improving moves; accepts worsening moves with probability `exp(-Δcost / T)`.
- Temperature starts at `T = 1000` and cools geometrically (`T *= 0.95`) each iteration until it becomes negligible, allowing more exploration early on and converging to hill-climbing-like behavior later.

For each `λ`, both algorithms are run **10 times** to measure average solution quality, average runtime, and stability (variance across runs), plus a head-to-head win/loss/tie count.

## Project structure

```
.
├── main.c              # C implementation: problem setup, HC, SA, benchmarking, CSV export
├── visualize.py         # Python script: reads the CSVs and produces all analysis plots
├── metrics.csv          # (generated) per-run results for HC/SA across all λ values
├── population.csv       # (generated) population point coordinates and weights
├── candidates.csv        # (generated) candidate site coordinates + HC/SA selection at λ=50
└── *.png                 # (generated) output plots from visualize.py
```

> Note: adjust the filenames above (`main.c`, `visualize.py`) if your local copies are named differently — these are the two source files the project consists of.

## How it works — pipeline

1. **`main.c`** generates the random population/candidate data (seeded with `srand(368)` for reproducibility), runs HC and SA 10 times each for every `λ` in `{1, 10, 50, 100}`, and prints a summary comparison table to the console.
2. It also exports three CSV files for downstream analysis:
   - `metrics.csv` — one row per (algorithm, λ, run) with hospitals built, total cost, and execution time.
   - `population.csv` — the population points and their weights.
   - `candidates.csv` — candidate site coordinates and whether each was selected by HC and/or SA, captured specifically at `λ = 50` (a balanced middle ground between too few and too many hospitals).
3. **`visualize.py`** loads these CSVs with pandas and produces 7 plots with matplotlib/seaborn:
   1. `λ` vs. number of hospitals built
   2. `λ` vs. total patient travel distance
   3. `λ` vs. final objective cost
   4. Average execution time comparison (HC vs. SA)
   5. Stability/variance of final cost across runs, faceted by `λ`
   6. Geographic map of population points and the hospitals HC/SA selected at `λ = 50`
   7. A parameter-tuning study on SA's cooling rate `α` (tested at 0.99, 0.999, 0.9999), showing cost convergence per iteration

## Requirements

- **C**: any standard C compiler (gcc/clang), uses only the standard library (`stdio.h`, `stdlib.h`, `string.h`, `math.h`, `time.h`).
- **Python 3** with:
  ```
  pandas
  numpy
  matplotlib
  seaborn
  ```

## Running it

```bash
# 1. Compile and run the C simulation — generates the CSV files
gcc -O2 -o hospital_sim main.c -lm
./hospital_sim

# 2. Generate all plots from the results
pip install pandas numpy matplotlib seaborn
python visualize.py
```

The console output from step 1 prints a per-`λ` summary (average hospitals opened, average cost, average runtime, and HC-vs-SA win count) for a quick numeric comparison, while step 2 produces the visual analysis as PNG files in the same directory.

## Key findings (from the benchmark design)

- Increasing `λ` pushes both algorithms toward opening fewer hospitals, trading off patient travel distance against construction cost.
- Simulated Annealing's ability to accept temporarily worse moves lets it escape local optima that pure Hill Climbing gets stuck in, generally yielding lower-cost solutions at the expense of longer runtime.
- The cooling rate `α` in SA controls the exploration/exploitation tradeoff: slower cooling (`α` closer to 1) explores more before converging, at the cost of more iterations.
