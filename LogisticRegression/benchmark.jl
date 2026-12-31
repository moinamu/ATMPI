#=----------------------------------------------------------------------------
  BENCHMARK  Compare the methods on L1-regularized logistic regression, a
             convex problem built from real data (Example 2).
  Run:   julia LogisticRegression/benchmark.jl

  Setup:
    - Five LIBSVM datasets (folder data/): a9a, w8a, ijcnn1, phishing,
      mushrooms. All samples of each file are used.
    - ν = 0.005‖Dᵀb‖∞ / m for every dataset (m number of samples), as in
      Malitsky (2020).
    - Starting point x0 = 4(rand − 0.5), one per dataset with its own fixed
      seed, shared by all methods; every starting point of a method is x0.
    - Stopping rule: ‖x − J_1(x − B(x))‖ ≤ 1e-6, at most 20 000 iterations.
    - Parameters: Section 5 of the paper (parameters.jl); with L = ‖D‖₂²/(4m),
      GFRB γ = 0.25/L, FBF λ = 0.5/L, FBM λ = 1/L.
    - B is the gradient of a convex function and L-Lipschitz, so it is
      cocoercive and the forward-backward method (FBM) can be used. It is the natural simple method for this problem.
    - The adaptive methods (ATMPI, MFRBSM, aGRAAL, aGFRB) are run from two
      initial stepsizes: 0.1 (as in the other examples) and 10.
    - Every run is done once. The methods are compared by iterations and
      evaluations of B made by the method (those of the stopping test are not
      counted). The times in the
      log are single runs and are not meant for comparison.
    - Reported: iterations, evaluations of B, final residual, objective value,
      residual history, and the stepsizes of the adaptive methods.

  Execution:
    Step 1. Load the common code, the problem and the data reader.
    Step 2. Set the datasets, the stopping rule, the methods and the output folder.
    Step 3. Record the setup and print it.
    Step 4. For every dataset:
              4a. read the data and build the problem;
              4b. compute L;
              4c. build the starting point x0;
              4d. run every method once from x0;
              4e. store the result and save the results file.
    Step 5. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")
include("load_dataset.jl")


# ---- Step 2: datasets, stopping rule, methods, output folder ----------------

# Each dataset has its own seed for the starting point x0.
data_folder = joinpath(@__DIR__, "data")
datasets = [
    (name = "a9a",       file = "a9a.txt",       seed = 1),
    (name = "w8a",       file = "w8a.txt",       seed = 2),
    (name = "ijcnn1",    file = "ijcnn1.txt",    seed = 3),
    (name = "phishing",  file = "phishing.txt",  seed = 4),
    (name = "mushrooms", file = "mushrooms.txt", seed = 5),
]
ν_factor = 0.005             # ν = ν_factor · ‖Dᵀb‖∞ / m

# Stopping rule: residual ≤ 1e-6 or at most 20 000 iterations (values of Options()).
opt = Options()

BLAS.set_num_threads(1)      # as in the other benchmarks

# Initial stepsizes of the adaptive methods.
start        = 0.1           # the value used in all examples
second_start = 10.0

# Adaptive methods: name => how to run it from x0 with the initial stepsize s.
adaptive = [
    "ATMPI"  => (prob, x0, s, opt) -> solve_ATMPI( prob, x0, x0, x0, ATMPI_Params(λ1 = s),           opt),  # x₀, x₁, y₀
    "MFRBSM" => (prob, x0, s, opt) -> solve_MFRBSM(prob, x0, x0,     MFRBSM_Params(λ0 = s, λm1 = s), opt),  # x₋₁, x₀
    "aGRAAL" => (prob, x0, s, opt) -> solve_aGRAAL(prob, x0,         aGRAAL_Params(λ0 = s),          opt),  # x₀
    "aGFRB"  => (prob, x0, s, opt) -> solve_aGFRB( prob, x0, x0, x0, aGFRB_Params(λ0 = s, λm1 = s),  opt),  # x₋₁, x₀, x₁
]

# Methods with a fixed stepsize: name => how to run it from x0 with the constant L.
fixed = [
    "GFRB" => (prob, x0, L, opt) -> solve_GFRB(prob, x0, x0, x0, GFRB_Params(γ = 0.25 / L), opt),  # x₋₂, x₋₁, x₀
    "FBF"  => (prob, x0, L, opt) -> solve_FBF( prob, x0,         FBF_Params(λ = 0.5 / L),   opt),  # x₀
    "FBM"  => (prob, x0, L, opt) -> solve_FBM( prob, x0,         FBM_Params(λ = 1 / L),     opt),  # x₀
]

# Names in the results. "<name>_start2" is an adaptive method started from second_start.
adaptive_names = [name for (name, run) in adaptive]
second_names   = adaptive_names .* "_start2"
methods        = vcat(adaptive_names, [name for (name, run) in fixed])   # shown in the residual figure
all_runs       = vcat(methods, second_names)                             # shown in the tables and the log

# One output folder per benchmark execution, named by date and time.
run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results", run_id)
output_file   = joinpath(output_folder, "benchmark.jld2")
log_file      = joinpath(output_folder, "log.txt")


# ---- Step 3: record and print the setup -------------------------------------
setup = Dict(
    "problem"        => "logistic_regression",
    "datasets"       => datasets,
    "methods"        => methods,
    "adaptive"       => adaptive_names,
    "log_methods"    => all_runs,
    "start"          => start,
    "second_start"   => second_start,
    "nu_rule"        => "ν = 0.005‖Dᵀb‖∞ / m",
    "data"           => "all samples; original features; labels in {-1,+1}; no intercept",
    "initial_point"  => "x0 = 4(rand − 0.5), seed of the dataset, shared by all methods",
    "lipschitz"      => "L = (largest eigenvalue of DᵀD)/(4m)",
    "stopping"       => "‖x − J_1(x − B(x))‖ ≤ tol",
    "tolerance"      => opt.tol,
    "max_iterations" => opt.maxiter,
    "consecutive"    => opt.consecutive,
    "timing"         => "single runs, compilation included; not meant for comparison",
    "ATMPI"          => "θ = -0.1, μ = 0.9·bound, α_n = β_n = 1/(n+1)^1.001",
    "MFRBSM"         => "μ = 0.49",
    "aGRAAL"         => "φ = 1.5, λ_max = 1e6",
    "aGFRB"          => "α = δ = 0.01, ε = 1e-12, c₂ = 0.9(1−ε−α)/(2|δ|+2), c₁ = 0.9c₂, γ_0 = 0.1, γ_k = 0.1/k^1.001 (k ≥ 1)",
    "GFRB"           => "a = 0, b = 0.5, γ = 0.25/L",
    "FBF"            => "λ = 0.5/L",
    "FBM"            => "λ = 1/L",
    "julia_version"  => string(VERSION),
    "date"           => run_id,
)

println("Problem: L1-regularized logistic regression")
println("Datasets: ", join([d.name for d in datasets], ", "))
@printf("Stopping: residual ≤ %.1e | Max iterations: %d\n", opt.tol, opt.maxiter)
println("Results folder: ", output_folder)


# ---- Step 4: run every method on every dataset ------------------------------
results = Dict{String, Any}[]                 # one entry per dataset

for dataset in datasets

    # 4a. Read the data and build the problem.
    D, b = load_dataset(joinpath(data_folder, dataset.file))
    m = size(D, 1)
    ν = ν_factor * norm(D' * b, Inf) / m
    prob, data = make_problem(D, b, ν)

    # 4b. Lipschitz constant. For every L > 0 the fixed stepsizes satisfy their
    #     conditions: 0.25/L < 1/(3L) (GFRB, a = 0, b = 0.5), 0.5/L < 1/L (FBF),
    #     1/L < 2/L (FBM).
    L = lipschitz(D)
    @assert isfinite(L) && L > 0   "L must be positive"

    # 4c. Starting point (seed of this dataset) and dataset information.
    x0 = 4 .* (rand(MersenneTwister(dataset.seed), data.n) .- 0.5)
    r = Dict{String, Any}(
        "case" => dataset.name,
        "m"    => m,
        "n"    => data.n,
        "nnz"  => count(!iszero, nonzeros(D)),
        "nu"   => ν,
        "L"    => L,
        "seed" => dataset.seed,
        "x0"   => x0,
    )
    push!(results, r)

    print_run_header(prob, opt)
    @printf("  %s | m = %d | n = %d | ν = %.4g | L = %.4g\n", dataset.name, m, data.n, ν, L)

    # 4d. All runs of this dataset: name in the results => run.
    runs = vcat(
        [name            => () -> run(prob, x0, start, opt)        for (name, run) in adaptive],
        [name            => () -> run(prob, x0, L, opt)            for (name, run) in fixed],
        [name * "_start2" => () -> run(prob, x0, second_start, opt) for (name, run) in adaptive])

    for (key, run) in runs
        sol    = run()
        finite = all(isfinite, sol.x)

        # 4e. Store, print and save.
        r[key]                = sol
        r[key * "_status"]    = !finite ? "nonfinite" : sol.converged ? "converged" : "maxiter"
        r[key * "_objective"] = finite ? objective(D, b, ν, sol.x) : NaN
        r[key * "_residual"]  = last_stop_value(sol)
        @printf("  %-14s iter = %6d   #B = %6d   residual = %.2e   h(x) = %.10f   %s\n",
                key, sol.iter, sol.evals_B, r[key * "_residual"], r[key * "_objective"],
                r[key * "_status"])
        save_results(output_file, setup, results)    # file updated after each run
    end
end


# ---- Step 5: log and report -------------------------------------------------
write_log(log_file, setup, results)
println("\nSaved: ", output_file)
println("Log  : ", log_file)
