# ATMPI_R1 — Julia code for the numerical experiments (revision R1)

Julia code for the numerical section of

> M. Uddin, F. Babu, M. Alshahrani, X. Zhao,
> *An Adaptive Tseng-Type Method with Averaging and Extrapolation from the Past
> for Variational Inclusion Problems.*

The proposed method (ATMPI, Algorithm 1 of the paper) is compared with
MFRBSM (Hieu, Anh, Muu 2021), aGRAAL (Malitsky 2020), GFRB (Nguyen 2026,
Corollary 3.1), FBF (Tseng 2000) and aGFRB (Soe, Vetrivel, Yao 2026,
Algorithm 1) on the affine inclusion problem, logistic regression and a matrix
game. On logistic regression, where B is a gradient, the forward-backward method
(FBM) is added. The matrix game also illustrates the ergodic rate of the graph gap.
Compressed sensing and optimal control are extra examples, not in the paper.

## Install

Julia 1.9 or newer. From this folder:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

This installs JLD2 (results files), Plots and LaTeXStrings (figures).

## Run

Every command is run from this folder. Each benchmark writes a new folder
`results/<date_time>/` with `benchmark.jld2` and `log.txt` (the θ study and the
ablation use their own file names); the table and
figure scripts always read the newest folder and write their `.tex`, `.pdf`
and `.png` files into it.

| Example | Commands (in this order) | Paper output |
|---|---|---|
| Affine inclusion | `julia --project=. AffineInclusion/benchmark.jl`<br>`julia --project=. AffineInclusion/tables.jl`<br>`julia --project=. AffineInclusion/figures.jl` | Table 1, Figure 1 |
| Effect of θ (affine) | `julia --project=. AffineInclusion/theta_effect.jl`<br>`julia --project=. AffineInclusion/theta_table.jl` | Table 2 (folder `results_theta/`) |
| Ablation (affine): θ = 0 / −0.1, with / without stepsize growth | `julia --project=. AffineInclusion/ablation.jl`<br>`julia --project=. AffineInclusion/ablation_table.jl` | ablation table (folder `results_ablation/`) |
| Matrix game (graph gap) | `julia --project=. MatrixGame/benchmark.jl`<br>`julia --project=. MatrixGame/figures.jl` | comparison table, gap figure |
| Logistic regression | `julia --project=. LogisticRegression/benchmark.jl`<br>`julia --project=. LogisticRegression/tables.jl`<br>`julia --project=. LogisticRegression/figures.jl` | tables of the datasets, iterations and evaluations of B, objective and residual; residual figure |
| Compressed sensing | `julia --project=. CompressedSensing/benchmark.jl`<br>`julia --project=. CompressedSensing/tables.jl`<br>`julia --project=. CompressedSensing/figures.jl` | iteration/time table; MSE and signal recovery figures |
| Optimal control | `julia --project=. OptimalControl/benchmark.jl`<br>`julia --project=. OptimalControl/tables.jl`<br>`julia --project=. OptimalControl/figures.jl` | iteration/time/objective table; residual and control/state figures |

The run times in the paper are those of one machine; the log file of each
run records the date, the Julia version, the processor and the memory.

## Common setup

- Stopping rule (except in the matrix game): natural residual ‖x − J₁(x − B(x))‖ ≤ 10⁻⁶ (in the norm of
  the problem), at most 20 000 iterations. The test is evaluated at every
  iteration, but it is not timed: the clock is paused during the test.
- Timing: elapsed time from Julia's monotonic high-resolution clock
  (`time_ns`), one BLAS thread, `GC.gc()` before every run; every run is
  repeated 5 times and the median time is reported.
  This holds for the affine, compressed sensing and optimal control benchmarks.
  Logistic regression and the matrix game are run once and compared by iterations
  and evaluations of B, not by time. Only the evaluations made by the method are
  counted, not those of the stopping test or of the gap.
- The residual history starts at n = 0 (the starting point), before the timer.
- All starting points of a method are equal to the common starting point x0.
- Before the timed runs each benchmark runs every method once on a small
  problem (warm-up), so Julia's compilation time is not measured.
- Parameters (`src/parameters.jl`): ATMPI θ = −0.1, μ = 0.9·√((1+θ)/(2(2+θ))),
  λ₁ = 0.1, α_n = β_n = 1/(n+1)^1.001; MFRBSM μ = 0.49, λ₀ = λ₋₁ = 0.1;
  aGRAAL φ = 1.5, λ₀ = 0.1, λ_max = 10⁶; GFRB a = 0, b = 0.5, γ = 0.25/L;
  FBF λ = 0.5/L; FBM λ = 1/L; aGFRB α = δ = 0.01, ε = 10⁻¹², c₂ = 0.9(1 − ε − α)/(2|δ| + 2),
  c₁ = 0.9c₂, γ_0 = 0.1, γ_k = 0.1/k^1.001 (k ≥ 1), λ₀ = λ₋₁ = 0.1.

| Example | Data | Starting point | L |
|---|---|---|---|
| Affine inclusion | m = 200, 500, 1000, 2000; ten problems per m (seeds 1–10); tables give means, figure shows seed 1 | N(0,1) entries | ‖M‖₂ |
| Logistic regression | a9a, w8a, ijcnn1, phishing, mushrooms (all samples); ν = 0.005‖Dᵀb‖∞/m; initial stepsizes 0.1 and 10 | 4(rand − 0.5), seeds 1–5 | ‖D‖₂²/(4m), from the largest eigenvalue of DᵀD |
| Compressed sensing | (K, M, N) = (20,128,512), (40,256,1024), (60,512,2048) (seeds 1–3); ω = 0.005‖Cᵀb‖∞ | 0 | ‖C‖₂² |
| Optimal control | N = 100, 200, 500, 1000; T = 2; ‖u‖_h = √h‖u‖₂ | uniform in [−1, 1], seeds 1–4 | 4 |
| Matrix game | P ∈ R^{100×100}, entries uniform in [−1, 1] (seed 1); θ = 0, −0.1, −0.5; 20 000 iterations | random points of the simplices | ‖P‖₂ |
| Matrix game, comparison | p = q = 50, 100, 200; ten games each (seeds 101–110, 1–10, 201–210); stop at gap ≤ 10⁻⁴ or 20 000 evaluations of B, the initial ones included | random points of the simplices | ‖P‖₂ |

## Folders

```
ATMPI/
├── Project.toml                 packages
├── src/                         code shared by all examples
│   ├── include.jl               loads everything below in the right order
│   ├── deps.jl                  packages
│   ├── types.jl                 Problem, Solution
│   ├── stopping.jl              Options, stopping rules
│   ├── parameters.jl            parameters of the methods
│   ├── algorithms/              ATMPI, MFRBSM, aGRAAL, GFRB, FBF, aGFRB, FBM
│   └── utils/                   printing, saving/log, tables, figures
├── AffineInclusion/             problem, benchmark, tables, figures, θ study
├── LogisticRegression/          problem, data reader, benchmark, tables, figures; data/
├── CompressedSensing/           problem, benchmark, tables, figures
├── OptimalControl/              problem, benchmark, tables, figures
└── MatrixGame/                  problem, benchmark, figures (graph gap)
```

## Adding a method

1. Write `src/algorithms/NEW.jl` with `solve_NEW(prob, x0, ..., para, opt)`
   returning a `Solution` (copy the structure of `FBF.jl`), and its
   parameter struct in `src/parameters.jl`.
2. Add `include("algorithms/NEW.jl")` to `src/include.jl`.
3. Add one line to the list of methods of each `benchmark.jl` (`runs`; `adaptive` or
   `fixed` for logistic regression; `compared` for the matrix game), e.g.
   `"NEW" => (prob, x0, L, opt) -> solve_NEW(prob, x0, NEW_Params(), opt)`.
4. Optionally add its colour to `METHOD_STYLE` in `src/utils/figures.jl`.

The tables and figures read the methods from the results, so they need no change.
