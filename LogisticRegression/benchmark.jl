#=----------------------------------------------------------------------------
  BENCHMARK  Compare the methods on L1-regularized logistic regression
             (Example 2).
  Run:   julia LogisticRegression/benchmark.jl

  Setup:
    - Five LIBSVM datasets (folder data/): a9a, w8a, ijcnn1 with their
      official test files; phishing and mushrooms (no test file) split at
      random into 80% training and 20% test data (split seed 1).
    - The problem is solved on the training data; accuracy and F1-score
      are computed on the test data.
    - ν = 0.005‖Dᵀb‖∞ / m for every dataset (D, b training data, m number
      of training samples), as in Malitsky (2020).
    - Starting point x0 = 4(rand − 0.5), one per dataset with its own fixed
      seed, shared by all methods; every starting point of a method is x0.
    - Stopping rule: ‖x − J_1(x − B(x))‖ ≤ 1e-6, at most 20 000 iterations;
      the test is evaluated at every iteration, but its cost is not timed.
    - Timing: one BLAS thread; every run is repeated 5 times and the median
      time is reported.
    - Parameters: Section 5 of the paper (parameters.jl); GFRB γ = 0.25/L and
      FBF λ = 0.5/L with L = ‖D‖₂² / (4m).
    - Reported: iterations, run time, residual history, final objective
      value h(x), test accuracy and F1-score, and the accuracy and F1-score
      of always predicting the larger class (tables.jl, figures.jl).

  Execution:
    Step 1. Load the common code, the problem, the data reader and the metrics.
    Step 2. Set the datasets, the stopping rule, the methods and the output folder.
    Step 3. Record the setup and print it.
    Step 4. Warm-up (compilation time is not measured).
    Step 5. For every dataset:
              5a. read the data and build the problem;
              5b. compute L and check the stepsizes of GFRB and FBF;
              5c. build the starting point x0 and save the dataset information;
              5d. run every method once from x0;
              5e. determine the status and the test metrics of every run;
              5f. print the result and save the results file.
    Step 6. Write the log and report where the results are saved.
----------------------------------------------------------------------------=#


# ---- Step 1: load the code --------------------------------------------------
include("../src/include.jl")
include("problem.jl")
include("load_dataset.jl")
include("metrics.jl")


# ---- Step 2: datasets, stopping rule, methods, output folder ----------------

# Datasets. test = "" means: random 80/20 split of the training file.
# Each dataset has its own seed for the starting point x0.
data_folder = joinpath(@__DIR__, "data")
datasets = [
    (name = "a9a",       train = "a9a.txt",       test = "a9a.t",    seed = 1),
    (name = "w8a",       train = "w8a.txt",       test = "w8a.t",    seed = 2),
    (name = "ijcnn1",    train = "ijcnn1.txt",    test = "ijcnn1.t", seed = 3),
    (name = "phishing",  train = "phishing.txt",  test = "",         seed = 4),
    (name = "mushrooms", train = "mushrooms.txt", test = "",         seed = 5),
]
test_fraction = 0.2          # used only for a random split
split_seed    = 1
ν_factor      = 0.005        # ν = ν_factor · ‖Dᵀb‖∞ / m

# Stopping rule: residual ≤ 1e-6 or at most 20 000 iterations (values of Options()).
opt = Options()

# Timing: one BLAS thread for every method, and each run is repeated
# `repeats` times; the reported time is the median of the run times.
BLAS.set_num_threads(1)
repeats = 5

# Fixed stepsizes of GFRB and FBF, computed from the Lipschitz constant L.
gfrb_params(L) = GFRB_Params(γ = 0.25 / L)
fbf_params(L)  = FBF_Params(λ = 0.5 / L)

# Methods of the comparison: name => how to run it from x0.
# The order is the order of the tables and figures. To add a method, add one line.
runs = [
    "ATMPI"  => (prob, x0, L, opt) -> solve_ATMPI( prob, x0, x0, x0, ATMPI_Params(),  opt),  # x₀, x₁, y₀
    "MFRBSM" => (prob, x0, L, opt) -> solve_MFRBSM(prob, x0, x0,     MFRBSM_Params(), opt),  # x₋₁, x₀
    "aGRAAL" => (prob, x0, L, opt) -> solve_aGRAAL(prob, x0,         aGRAAL_Params(), opt),  # x₀
    "GFRB"   => (prob, x0, L, opt) -> solve_GFRB(  prob, x0, x0, x0, gfrb_params(L),  opt),  # x₋₂, x₋₁, x₀
    "FBF"    => (prob, x0, L, opt) -> solve_FBF(   prob, x0,         fbf_params(L),   opt),  # x₀
    "aGFRB"  => (prob, x0, L, opt) -> solve_aGFRB( prob, x0, x0, x0, aGFRB_Params(),  opt),  # x₋₁, x₀, x₁
]
methods = [name for (name, run) in runs]

# One output folder per benchmark execution, named by date and time.
run_id        = Dates.format(now(), "yyyymmdd_HHMMSS")
output_folder = joinpath(@__DIR__, "results", run_id)
output_file   = joinpath(output_folder, "benchmark.jld2")
log_file      = joinpath(output_folder, "log.txt")


# ---- Step 3: record and print the setup -------------------------------------

# Parameters as text (functions such as α_n cannot be stored in the results file).
p = ATMPI_Params()
atmpi_text  = @sprintf("θ = %g, μ = %.4f, λ1 = %g, α_n = β_n = 1/(n+1)^1.001", p.θ, p.μ, p.λ1)
q = MFRBSM_Params()
mfrbsm_text = @sprintf("μ = %g, λ0 = λ-1 = %g", q.μ, q.λ0)
r = aGRAAL_Params()
agraal_text = @sprintf("φ = %g, λ0 = %g, λ_max = %g", r.φ, r.λ0, r.λ_max)
g = aGFRB_Params()
agfrb_text  = @sprintf("α = %g, δ = %g, ε = %g, c₁ = %.4f, c₂ = %.4f, γ_k = 0.1/k^1.001, λ0 = λ-1 = %g",
                       g.α, g.δ, g.ε, g.c1, g.c2, g.λ0)

setup = Dict(
    "problem"        => "logistic_regression",
    "datasets"       => datasets,
    "methods"        => methods,
    "split_rule"     => "official LIBSVM test file if given; otherwise random 80/20 split",
    "test_fraction"  => test_fraction,
    "split_seed"     => split_seed,
    "nu_rule"        => "ν = 0.005‖Dᵀb‖∞ / m (training data)",
    "preprocessing"  => "original features; labels in {-1,+1}; no intercept",
    "evaluation"     => "fit on the training data; accuracy and F1 on the test data",
    "initial_point"  => "x0 = 4(rand − 0.5), seed of the dataset, shared by all methods",
    "lipschitz"      => "L = ‖D‖₂²/(4m), ‖D‖₂ by power iteration (tol 1e-10)",
    "stopping"       => "‖x − J_A(x − B(x))‖ ≤ tol (stopping test not timed)",
    "tolerance"      => opt.tol,
    "max_iterations" => opt.maxiter,
    "consecutive"    => opt.consecutive,
    "timing"         => "median of $(repeats) runs; one BLAS thread; stopping test not timed",
    "ATMPI"          => atmpi_text,
    "MFRBSM"         => mfrbsm_text,
    "aGRAAL"         => agraal_text,
    "aGFRB"          => agfrb_text,
    "GFRB"           => "a = 0, b = 0.5, γ = 0.25/L",
    "FBF"            => "λ = 0.5/L",
    "julia_version"  => string(VERSION),
    "date"           => run_id,
)

println("Problem: L1-regularized logistic regression")
println("Datasets: ", join([d.name for d in datasets], ", "))
@printf("Stopping: residual ≤ %.1e | Max iterations: %d\n", opt.tol, opt.maxiter)
println("ATMPI : ", atmpi_text)
println("MFRBSM: ", mfrbsm_text)
println("aGRAAL: ", agraal_text)
println("aGFRB : ", agfrb_text)
println("GFRB  : a = 0, b = 0.5, γ = 0.25/L")
println("FBF   : λ = 0.5/L")
println("\nResults folder: ", output_folder)


# ---- Step 4: warm-up --------------------------------------------------------
# The first call of a Julia function includes its compilation. Each method is
# run once on a small random problem, and these runs are not saved.
let
    rng = MersenneTwister(0)
    D = sprandn(rng, 50, 20, 0.3)
    b = [x > 0 ? 1.0 : -1.0 for x in randn(rng, 50)]
    prob, data = make_problem(D, b, 0.01)
    L  = largest_singular_value(D)^2 / (4 * data.m)
    x0 = 4 .* (rand(rng, data.n) .- 0.5)
    for (name, run) in runs
        run(prob, x0, L, Options(maxiter = 5))
    end
    classification_metrics(D, b, x0)
end


# ---- Step 5: run every method on every dataset ------------------------------
results = Dict{String, Any}[]                 # one entry per dataset

for c in 1:length(datasets)

    dataset = datasets[c]

    # 5a. Read the data and build the problem on the training part.
    test_path = dataset.test == "" ? "" : joinpath(data_folder, dataset.test)
    D_train, b_train, D_test, b_test, split = load_dataset(
        joinpath(data_folder, dataset.train), test_path;
        test_fraction = test_fraction, split_seed = split_seed)

    m_train = size(D_train, 1)
    ν = ν_factor * norm(D_train' * b_train, Inf) / m_train
    prob, data = make_problem(D_train, b_train, ν)

    # 5b. Lipschitz constant (before the solvers, not timed) and the
    #     conditions on the fixed stepsizes of GFRB and FBF.
    L = largest_singular_value(D_train)^2 / (4 * m_train)
    gfrb = gfrb_params(L)
    fbf  = fbf_params(L)
    @assert gfrb.γ < (1 - gfrb.a) / (2 * L * (1 + abs(gfrb.b)))   "GFRB: γ violates Corollary 3.1"
    @assert fbf.λ < 1 / L                                         "FBF: λ must be smaller than 1/L"

    # 5c. Starting point (seed of this dataset) and dataset information,
    #     with the baseline of always predicting the larger class.
    x0 = 4 .* (rand(MersenneTwister(dataset.seed), data.n) .- 0.5)
    majority_accuracy, majority_f1 = majority_metrics(b_test)

    push!(results, Dict{String, Any}(
        "case"    => dataset.name,
        "split"   => split,
        "m_train" => m_train,
        "m_test"  => size(D_test, 1),
        "n"       => data.n,
        "nu"      => ν,
        "L"       => L,
        "seed"    => dataset.seed,
        "x0"      => x0,
        "majority_accuracy" => 100 * majority_accuracy,   # in percent
        "majority_f1"       => majority_f1,
    ))

    print_run_header(prob, opt)
    @printf("  %s split | train %d | test %d | n = %d | ν = %.4g | L = %.4g\n",
            split, m_train, size(D_test, 1), data.n, ν, L)

    sols = Solution[]
    for (method, run) in runs

        # 5d. Run the method `repeats` times from x0. The iterates are the
        #     same in every run; the reported time is the median.
        times = Float64[]
        sol = nothing
        for k in 1:repeats
            GC.gc()                                  # no garbage collection from earlier runs
            sol = run(prob, x0, L, opt)
            push!(times, sol.time)
        end
        sol = with_time(sol, median(times))
        results[c][method * "_times"] = times        # all run times, for the log

        # 5e. Status of the run and test metrics (not timed).
        if any(isnan, sol.x) || any(isinf, sol.x)
            status = "nonfinite"
        elseif sol.converged
            status = "converged"
        else
            status = "maxiter"
        end
        accuracy, f1 = classification_metrics(D_test, b_test, sol.x)
        h = all(isfinite, sol.x) ? objective(D_train, b_train, ν, sol.x) : NaN

        # 5f. Store, print and save.
        results[c][method]               = sol
        results[c][method * "_status"]   = status
        results[c][method * "_accuracy"] = 100 * accuracy      # in percent
        results[c][method * "_f1"]       = f1
        results[c][method * "_objective"] = h
        push!(sols, sol)
        print_run(sol)
        @printf("            h(x) = %.10f   test accuracy = %.2f %%   F1 = %.4f\n",
                h, 100 * accuracy, f1)

        save_results(output_file, setup, results)    # file updated after each run
    end

    print_summary(sols)
end


# ---- Step 6: log and report -------------------------------------------------
write_log(log_file, setup, results)
println("\nSaved: ", output_file)
println("Log  : ", log_file)
